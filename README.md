# omlx-audio-proxy

OpenAI-compatible audio proxy for [oMLX](https://github.com/jundot/omlx): named voices with per-language targets and reference clips, text splitting across languages, and WAV/PCM/MP3/Opus/FLAC conversion on the TTS front. Handles TTS (`/v1/audio/speech`) and STT (`/v1/audio/transcriptions`).

Clients (Hermes, Open WebUI, scripts) speak plain OpenAI audio API and only pass a `voice` name; the proxy resolves the voice profile, detects language per sentence, splits the text into language runs, and calls oMLX `/v1/audio/speech` with the right model, native preset or `ref_audio`/`ref_text` clone for each run. The segments are concatenated/streamed into one response.

Derived from the earlier `audio_to_wav_cpp/proxy.py` STT converter (FastAPI + httpx + ffmpeg), rewritten to route TTS as well.

## Endpoints

| Route | Description |
|---|---|
| `POST /v1/audio/speech` | TTS. JSON body: `input` (required), `voice` (profile name), `model` (only for passthrough when `voice` is not a profile), `response_format` (`wav`\|`pcm`\|`mp3`\|`opus`\|`flac`, default `wav`), `stream` (bool), `language` (skip detection), `instructions`, `speed`, `ref_audio`/`ref_text` (override clone), sampling params. |
| `GET /v1/audio/voices` | Lists registry voices + `details` (languages, models). |
| `POST /v1/audio/transcriptions` | STT multipart passthrough. Converts uploaded audio to 16 kHz mono 16-bit WAV before calling oMLX (disable with `STT_CONVERT=false`). Uses `stt.default_model` from `voices.yaml` if `model` is omitted. |
| `GET /health` | Liveness + registry summary. |

Streaming responses set `X-Audio-Sample-Rate: 24000`; `pcm` is raw s16le 24 kHz mono, `wav` is a single streaming header (unknown length) followed by PCM, `mp3`/`opus`/`flac` are ffmpeg streams.

## Voice registry (`voices.yaml`)

```yaml
default_voice: sky
stt:
  default_model: Qwen3-ASR-1.7B-8bit
voices:
  sky:
    default:
      model: OmniVoice-bfloat16
      ref_audio: /Users/florian/audio_models/sky/sky.wav
      # ref_text_file: assets/sky/ref_text.txt
      ref_text: >-
        Welcome to the presentation. Today, we will explore the latest
        advancements in digital technology.
    languages:
      de: { model: Voxtral-4B-TTS-2603-mlx-4bit, voice: neutral_male }
      fr: { model: Voxtral-4B-TTS-2603-mlx-4bit, voice: fr_male }
```

Target keys: `model` (required), `voice` (native preset for the backend model), `ref_audio` + `ref_text` or `ref_text_file` (voice cloning; `ref_audio` may be relative to `voices.yaml`), `language`, `instructions`, `speed`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_tokens`, `cfg_scale`, `streaming_interval`. Request-level values override entry defaults; request `ref_audio`/`ref_text` overrides the entry's reference for all runs.

Language routing: sentences are detected with `lingua-language-detector` (fallback: `py3langid` if installed); consecutive same-language sentences merge into one backend call; short/ambiguous sentences inherit a neighbour's language. Pass `language: "xx"` to bypass detection. If a language has no entry under `languages`, the voice's `default` target is used. If a `voice` is not in the registry and `model` is supplied, the request is forwarded to oMLX verbatim (so `model=Voxtral-…`, `voice=casual_male` still works).

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `OMLX_BASE_URL` | `http://127.0.0.1:8001/v1` | oMLX API root |
| `OMLX_API_KEY` | read from `~/.omlx/settings.json` | Bearer token for oMLX |
| `VOICES_FILE` | `./voices.yaml` | voice registry path |
| `HOST` / `PORT` | `127.0.0.1` / `9091` | listen address |
| `OMLX_AUDIO_PROXY_FFMPEG` | `ffmpeg` in PATH (falls back to `/opt/homebrew/bin/ffmpeg`) | ffmpeg binary |
| `STT_CONVERT` / `STT_SAMPLE_RATE` | `true` / `16000` | convert uploads to PCM16 WAV before forwarding |
| `TTS_SAMPLE_RATE` | `24000` | canonical internal/output sample rate |
| `DEFAULT_VOICE` | `default_voice` from YAML | default voice profile |
| `STT_DEFAULT_MODEL` | `stt.default_model` from YAML | fallback STT model |

## Run locally (uv)

```bash
uv sync                       # creates .venv from pyproject.toml / uv.lock (Python 3.11 via .python-version)
uv run python -m omlx_audio_proxy --voices voices.yaml
# or: uv run uvicorn omlx_audio_proxy.app:app --host 127.0.0.1 --port 9091
```

Example requests:

```bash
curl -s http://127.0.0.1:9091/v1/audio/voices
curl -s -X POST http://127.0.0.1:9091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, how are you today? Bonjour, comment allez-vous ?","voice":"sky","response_format":"mp3"}' \
  -o out.mp3
curl -s http://127.0.0.1:9091/v1/audio/transcriptions \
  -F file=@out.mp3 -F model=Qwen3-ASR-1.7B-8bit
```

## Tests

```bash
uv run pytest -q                                  # unit tests (no oMLX needed)
RUN_LIVE=1 uv run python tests/live_smoke.py      # against local oMLX
```

Live smoke exercises WAV/PCM/MP3 buffered + streamed TTS, cross-language routing (OmniVoice en + Voxtral fr), `/voices`, and STT conversion on mp3/wav round trips.

## Deployment (macstudio, launchd)

Prerequisites on the host: `uv sync` has been run once in the repo directory (venv at `.venv/`), `ffmpeg` is installed (`/opt/homebrew/bin/ffmpeg`), and oMLX is running on `http://127.0.0.1:8001/v1`. The oMLX API key is read from `~/.omlx/settings.json` automatically (the plist sets `HOME` so the lookup works), or set `OMLX_API_KEY` in the plist's `EnvironmentVariables`.

A sample LaunchDaemon plist is provided: `com.omlx_audio_proxy.plist`. It runs `.venv/bin/python -m omlx_audio_proxy` as `florian`, from `/Users/florian/omlx-audio-proxy`, listening on `127.0.0.1:9091`, writing logs to the repo directory. Edit paths if the repo lives elsewhere.

Install and load:

```bash
sudo cp /Users/florian/omlx-audio-proxy/com.omlx_audio_proxy.plist /Library/LaunchDaemons/
sudo chown root:wheel /Library/LaunchDaemons/com.omlx_audio_proxy.plist
sudo launchctl bootstrap system /Library/LaunchDaemons/com.omlx_audio_proxy.plist
```

Stop / restart:

```bash
sudo launchctl bootout system/com.omlx_audio_proxy
sudo launchctl bootstrap system /Library/LaunchDaemons/com.omlx_audio_proxy.plist
```

Health check: `curl -s http://127.0.0.1:9091/health`.

Expose it on the LAN with a Caddy vhost (same pattern as the other macstudio services):

```
tts.macstudio.lan {
    tls /etc/ssl/certs/_wildcard.macstudio.lan.pem /etc/ssl/certs/_wildcard.macstudio.lan-key.pem
    reverse_proxy localhost:9091
}
```

Then point Hermes (`tts.openai.base_url` / `stt.openai.base_url`) or any OpenAI-compatible client at `https://tts.macstudio.lan/v1`.
