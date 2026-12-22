"""Async HTTP client for oMLX's OpenAI-compatible audio endpoints."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, Optional

import httpx


class BackendError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class OMLXClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    def _headers(self, content_type: Optional[str] = None) -> Dict[str, str]:
        h = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        if content_type:
            h["Content-Type"] = content_type
        return h

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=10.0))
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def synthesize(self, payload: Dict[str, Any], timeout: Optional[float] = None) -> bytes:
        client = await self._get_client()
        try:
            resp = await client.post(
                f"{self.base_url}/audio/speech", json=payload, headers=self._headers(),
                timeout=timeout or self.timeout,
            )
        except httpx.HTTPError as exc:
            raise BackendError(502, f"oMLX request failed: {exc}") from exc
        if resp.status_code != 200:
            raise BackendError(resp.status_code, _error_message(resp))
        return resp.content

    async def stream_speech(self, payload: Dict[str, Any], timeout: Optional[float] = None) -> AsyncIterator[bytes]:
        """Yield raw bytes of a streamed /v1/audio/speech response (WAV container)."""
        client = await self._get_client()
        req = client.build_request(
            "POST", f"{self.base_url}/audio/speech", json=payload, headers=self._headers(),
            timeout=timeout or self.timeout,
        )
        try:
            resp = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            raise BackendError(502, f"oMLX request failed: {exc}") from exc
        try:
            if resp.status_code != 200:
                body = await resp.aread()
                raise BackendError(resp.status_code, _error_message_body(resp.status_code, body))
            async for chunk in resp.aiter_bytes(65536):
                if chunk:
                    yield chunk
        finally:
            await resp.aclose()

    async def transcribe(self, form_fields: Dict[str, str], file_bytes: bytes,
                         filename: str, content_type: str) -> httpx.Response:
        client = await self._get_client()
        files = {"file": (filename, file_bytes, content_type)}
        try:
            resp = await client.post(
                f"{self.base_url}/audio/transcriptions", data=form_fields, files=files,
                headers=self._headers(), timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise BackendError(502, f"oMLX request failed: {exc}") from exc
        if resp.status_code != 200:
            raise BackendError(resp.status_code, _error_message(resp))
        return resp


def _error_message(resp: httpx.Response) -> str:
    return _error_message_body(resp.status_code, resp.content)


def _error_message_body(status: int, body: bytes) -> str:
    text = body.decode("utf-8", "replace")
    try:
        import json

        data = json.loads(text)
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(data, dict) and data.get("detail"):
            return str(data["detail"])
    except Exception:
        pass
    return text[:2000] or f"upstream error {status}"
