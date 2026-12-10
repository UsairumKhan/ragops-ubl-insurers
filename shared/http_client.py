from __future__ import annotations

import asyncio
import random
import socket
from urllib.parse import urlparse

import httpx


async def post_with_failover(
    base_url: str,
    path: str,
    json_payload: dict,
    timeout: float = 15.0,
    max_retries: int = 3,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """POST to an internal microservice with DNS replica discovery and bounded retries."""
    parsed = urlparse(base_url)
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    scheme = parsed.scheme or "http"

    # Discover all replica IPs via Docker DNS so dead replicas are bypassed immediately
    candidate_urls: list[str] = []
    try:
        infos = await asyncio.to_thread(
            socket.getaddrinfo, host, port, socket.AF_INET, socket.SOCK_STREAM
        )
        ips = list({info[4][0] for info in infos})
        random.shuffle(ips)
        candidate_urls = [f"{scheme}://{ip}:{port}{path}" for ip in ips]
    except Exception:
        pass

    if not candidate_urls:
        candidate_urls = [f"{base_url.rstrip('/')}{path}"]

    last_exc: Exception | None = None
    attempts = max(max_retries, len(candidate_urls))

    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(attempts):
            target = candidate_urls[attempt % len(candidate_urls)]
            try:
                resp = await client.post(target, json=json_payload, headers=headers)
                if resp.status_code >= 500:
                    last_exc = httpx.HTTPStatusError(
                        f"Upstream 5xx: {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                    if attempt < attempts - 1:
                        await asyncio.sleep(min(0.2 * (2**attempt), 1.5))
                        continue
                return resp
            except (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                if attempt < attempts - 1:
                    await asyncio.sleep(min(0.2 * (2**attempt), 1.5))
                    continue

    raise last_exc or RuntimeError(f"Failed calling {base_url}{path}")
