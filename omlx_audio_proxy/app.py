"""FastAPI application: OpenAI-compatible /v1/audio/speech, /voices and /transcriptions."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict

from .backend import BackendError, OMLXClient
from .config import Settings, load_voices_document
from .ffmpeg import (
    FFmpegError,
    OUTPUT_FORMATS,
    encode_pcm,
    encode_pcm_stream,
    transcode_wav_to_pcm,
    transcode_to_wav_pcm16,
)
from .languages import LanguageRun, resolve_runs
from .registry import RegistryError, VoiceRegistry, VoiceTarget
from .wavutil import WavFormatError, WavStreamParser, canonical_pcm_from_wav, wav_header

logger = logging.getLogger("omlx_audio_proxy")

MEDIA_TYPES = {
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "flac": "audio/flac",
}

# Request-level fields forwarded to the oMLX speech backend, in priority order
# (explicit request value wins over the voice-entry default).
PASSTHROUGH_FIELDS = (
    "instructions",
    "speed",
    "temperature",
    "top_k",
    "top_p",
    "repetition_penalty",
    "max_tokens",
    "cfg_scale",
    "streaming_interval",
)


class AudioSpeechRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: Optional[str] = None
    input: str
    voice: Optional[str] = None
    language: Optional[str] = None
    instructions: Optional[str] = None
    speed: Optional[float] = None
    response_format: Optional[str] = "wav"
    stream: Optional[bool] = False
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    repetition_penalty: Optional[float] = None
    max_tokens: Optional[int] = None
    cfg_scale: Optional[float] = None
    streaming_interval: Optional[float] = None


@dataclass
class Segment:
    target: VoiceTarget
    run: LanguageRun
    payload: Dict[str, Any]


def _http_error_from_backend(exc: BackendError) -> HTTPException:
    status = exc.status_code if 400 <= exc.status_code < 500 else 502
    return HTTPException(status_code=status, detail=exc.message)


def create_app(settings: Optional[Settings] = None, registry: Optional[VoiceRegistry] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    if registry is None:
        if not settings.voices_file.is_file():
            raise RegistryError(f"voices file not found: {settings.voices_file}")
        doc = load_voices_document(settings.voices_file)
        registry = VoiceRegistry.from_document(doc, settings.voices_file.resolve().parent)
        stt_default = (doc.get("stt") or {}).get("default_model") if isinstance(doc.get("stt"), dict) else None
        if stt_default and not settings.stt_default_model:
            settings.stt_default_model = str(stt_default)
    default_voice = settings.default_voice or registry.default_voice
    if default_voice and default_voice in registry.profiles:
        registry.default_voice = default_voice

    backend = OMLXClient(settings.backend_url, settings.api_key, settings.timeout)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await app.state.backend.close()

    app = FastAPI(title="oMLX Audio Proxy", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.registry = registry
    app.state.backend = backend

    def _resolve_plan(req: AudioSpeechRequest) -> List[Segment]:
        if not req.input or not req.input.strip():
            raise HTTPException(status_code=400, detail="'input' field must not be empty")
        if req.voice and req.voice in registry.profiles:
            profile = registry.get(req.voice)
            runs = resolve_runs(req.input, forced_language=req.language or None)
            if not runs:
                raise HTTPException(status_code=400, detail="'input' field must not be empty")
            plan: List[Segment] = []
            for run in runs:
                try:
                    target = profile.target_for(run.language)
                except RegistryError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                try:
                    payload = _profile_payload(target, run, req)
                except (RegistryError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                plan.append(Segment(target, run, payload))
            return plan
        # Passthrough mode: unknown/absent registry voice -> forward to oMLX verbatim.
        if not req.model:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown voice '{req.voice or ''}'. Use a registered voice "
                    f"({', '.join(registry.names()) or 'none'}) or supply 'model' for passthrough."
                ),
            )
        payload: Dict[str, Any] = {"model": req.model, "input": req.input, "response_format": "wav"}
        for field in ("voice", "language"):
            val = getattr(req, field)
            if val:
                payload[field] = val
        for field in PASSTHROUGH_FIELDS:
            val = getattr(req, field)
            if val is not None:
                payload[field] = val
        if req.ref_audio:
            if not req.ref_text:
                raise HTTPException(status_code=400, detail="'ref_text' is required with 'ref_audio'")
            payload["ref_audio"] = req.ref_audio
            payload["ref_text"] = req.ref_text
        target = VoiceTarget(model=req.model, voice=req.voice)
        return [Segment(target, LanguageRun(req.language, req.input), payload)]

    def _profile_payload(target: VoiceTarget, run: LanguageRun, req: AudioSpeechRequest) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"model": target.model, "input": run.text, "response_format": "wav"}
        if target.voice:
            payload["voice"] = target.voice
        language = target.language or req.language or run.language
        if language:
            payload["language"] = language
        for field in PASSTHROUGH_FIELDS:
            val = getattr(req, field)
            if val is None:
                val = target.extras.get(field)
            if val is not None:
                payload[field] = val
        if req.ref_audio:
            if not req.ref_text:
                raise ValueError("'ref_text' is required with 'ref_audio'")
            payload["ref_audio"] = req.ref_audio
            payload["ref_text"] = req.ref_text
        elif target.ref_audio_path is not None:
            target.ensure_loaded()
            payload["ref_audio"] = target.ref_audio_b64
            payload["ref_text"] = target.ref_text
        return payload

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "backend_url": settings.backend_url,
            "default_voice": registry.default_voice,
            "voices": registry.names(),
        }

    @app.get("/v1/audio/voices")
    async def list_voices(model: Optional[str] = None) -> Dict[str, Any]:
        return {
            "model": model or registry.default_voice,
            "voices": registry.names(),
            "details": registry.describe(),
        }

    @app.post("/v1/audio/speech")
    async def speech(request: AudioSpeechRequest, raw_request: Request):
        fmt = (request.response_format or "wav").lower()
        if fmt not in OUTPUT_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"response_format '{request.response_format}' is not supported; "
                       f"available formats: {', '.join(OUTPUT_FORMATS)}",
            )
        plan = _resolve_plan(request)
        sample_rate = settings.sample_rate
        headers = {"X-Audio-Sample-Rate": str(sample_rate)}

        if request.stream:
            return await _stream_response(plan, fmt, sample_rate)
        return await _buffered_response(plan, fmt, sample_rate, headers)

    async def _buffered_response(plan: List[Segment], fmt: str, sample_rate: int,
                                 headers: Dict[str, str]) -> Response:
        pcm_parts: List[bytes] = []
        for seg in plan:
            payload = dict(seg.payload)
            payload["response_format"] = "wav"
            try:
                wav_bytes = await app.state.backend.synthesize(payload)
            except BackendError as exc:
                raise _http_error_from_backend(exc) from exc
            try:
                pcm_parts.append(canonical_pcm_from_wav(wav_bytes, sample_rate))
            except WavFormatError:
                try:
                    pcm_parts.append(
                        await asyncio.to_thread(transcode_wav_to_pcm, wav_bytes, sample_rate, settings.ffmpeg)
                    )
                except FFmpegError as exc:
                    raise HTTPException(status_code=502, detail=f"upstream audio conversion failed: {exc}") from exc
        pcm = b"".join(pcm_parts)
        if not pcm:
            raise HTTPException(status_code=502, detail="upstream returned no audio")
        try:
            body = await asyncio.to_thread(
                encode_pcm, pcm, fmt, sample_rate, 1, settings.ffmpeg
            )
        except (FFmpegError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return Response(content=body, media_type=MEDIA_TYPES[fmt], headers=headers)

    async def _upstream_pcm(plan: List[Segment], sample_rate: int) -> AsyncIterator[bytes]:
        for seg in plan:
            payload = dict(seg.payload)
            payload["response_format"] = "wav"
            payload["stream"] = True
            parser = WavStreamParser()
            try:
                async for chunk in app.state.backend.stream_speech(payload):
                    data = parser.feed(chunk)
                    if parser.format is not None:
                        f = parser.format
                        if f.channels != 1 or f.bits_per_sample != 16 or f.sample_rate != sample_rate:
                            raise HTTPException(
                                status_code=502,
                                detail=(
                                    "upstream streaming WAV format is "
                                    f"{f.channels}ch/{f.bits_per_sample}bit/{f.sample_rate}Hz; "
                                    f"streaming expects 1ch/16bit/{sample_rate}Hz"
                                ),
                            )
                    if data:
                        yield data
            except BackendError as exc:
                raise _http_error_from_backend(exc) from exc
            if parser.format is None:
                raise HTTPException(status_code=502, detail="upstream returned an empty stream")

    async def _final_stream(plan: List[Segment], fmt: str, sample_rate: int) -> AsyncIterator[bytes]:
        pcm = _upstream_pcm(plan, sample_rate)
        if fmt == "pcm":
            async for chunk in pcm:
                yield chunk
        elif fmt == "wav":
            yield wav_header(sample_rate, 1, 16, None)
            async for chunk in pcm:
                yield chunk
        else:
            try:
                async for chunk in encode_pcm_stream(pcm, fmt, sample_rate, 1, settings.ffmpeg):
                    yield chunk
            except FFmpegError as exc:
                raise BackendError(500, str(exc)) from exc

    async def _stream_response(plan: List[Segment], fmt: str, sample_rate: int) -> StreamingResponse:
        gen = _final_stream(plan, fmt, sample_rate)
        ait = gen.__aiter__()
        try:
            first = await ait.__anext__()
        except StopAsyncIteration:
            raise HTTPException(status_code=502, detail="upstream returned no audio")
        except BackendError as exc:
            raise _http_error_from_backend(exc) from exc

        async def body() -> AsyncIterator[bytes]:
            yield first
            try:
                async for chunk in ait:
                    yield chunk
            except BackendError as exc:
                logger.warning("stream terminated early after headers: %s", exc.message)

        return StreamingResponse(
            body(),
            media_type=MEDIA_TYPES[fmt],
            headers={"X-Audio-Sample-Rate": str(sample_rate)},
        )

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        try:
            form = await request.form()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid multipart form: {exc}") from exc
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="'file' field is required")
        audio_bytes = await upload.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="uploaded file is empty")
        fields: Dict[str, str] = {}
        for key, value in form.multi_items():
            if key == "file":
                continue
            if isinstance(value, str) and value != "":
                fields[key] = value
        if not fields.get("model"):
            if settings.stt_default_model:
                fields["model"] = settings.stt_default_model
            else:
                raise HTTPException(status_code=400, detail="'model' field is required")
        filename = getattr(upload, "filename", None) or "audio"
        content_type = getattr(upload, "content_type", None) or "application/octet-stream"
        if settings.stt_convert:
            try:
                audio_bytes = await asyncio.to_thread(
                    transcode_to_wav_pcm16, audio_bytes, settings.stt_sample_rate, settings.ffmpeg
                )
            except FFmpegError as exc:
                raise HTTPException(status_code=400, detail=f"audio conversion failed: {exc}") from exc
            filename = "audio.wav"
            content_type = "audio/wav"
        try:
            resp = await app.state.backend.transcribe(fields, audio_bytes, filename, content_type)
        except BackendError as exc:
            raise _http_error_from_backend(exc) from exc
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )

    return app


app = create_app()
