"""Common framing for providers that send one JSON object per SSE data line."""

from __future__ import annotations

import json
from typing import Any, Iterator

import requests

from ..exceptions import APIConnectionError, APIError


def iter_events(response: requests.Response, provider: str) -> Iterator[dict[str, Any] | None]:
    """Yield None for an explicit [DONE] so callers can distinguish a dropped connection."""
    try:
        for raw in response.iter_lines():
            # SSE is UTF-8, even when requests defaults text/* to ISO-8859-1.
            line = (raw.decode("utf-8") if isinstance(raw, bytes) else raw).strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data:
                continue
            if data == "[DONE]":
                yield None
                return
            event = json.loads(data)
            if not isinstance(event, dict):
                raise APIError(f"{provider} sent a non-object stream event")
            if event.get("error") or event.get("type") == "error":
                raise APIError(f"{provider} reported a stream error", body=data)
            yield event
    except requests.RequestException as exc:
        raise APIConnectionError(f"{provider} stream interrupted") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise APIError(f"{provider} sent invalid stream data") from exc
