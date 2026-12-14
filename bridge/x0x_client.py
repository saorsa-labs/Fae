"""Async loopback HTTP client + config/CLI bridge for x0xd."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

import httpx
import tomli_w

from bridge.config import FaeConfig, default_x0x_config_dir, default_x0x_data_dir


class X0xClientError(RuntimeError):
    """Raised when x0xd returns an error or cannot be reached."""


class X0xClient:
    """Loopback HTTP client for x0xd (disables HTTP proxies per x0x convention)."""

    def __init__(self, cfg: FaeConfig | None = None) -> None:
        self.cfg = cfg or FaeConfig()
        self._client: httpx.AsyncClient | None = None

    def resolve_connection(self) -> tuple[str, str | None]:
        data_dir = default_x0x_data_dir(self.cfg.instance_name)
        base_url = self.cfg.x0x_api_url or os.environ.get("X0X_API_URL")
        if not base_url:
            port_file = data_dir / "api.port"
            if port_file.exists():
                addr = port_file.read_text(encoding="utf-8").strip()
                base_url = addr if addr.startswith("http") else f"http://{addr}"
            else:
                base_url = "http://127.0.0.1:12700"
        base_url = base_url.rstrip("/")

        token = self.cfg.x0x_api_token or os.environ.get("X0X_API_TOKEN")
        if not token:
            token_file = data_dir / "api-token"
            if token_file.exists():
                token = token_file.read_text(encoding="utf-8").strip()
        return base_url, token

    async def _get_client(self) -> tuple[httpx.AsyncClient, dict[str, str]]:
        base_url, token = self.resolve_connection()
        headers: dict[str, str] = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if self._client is None or str(self._client.base_url).rstrip("/") != base_url:
            if self._client is not None:
                await self._client.aclose()
            self._client = httpx.AsyncClient(base_url=base_url, timeout=15.0, trust_env=False)
        return self._client, headers

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
    ) -> Any:
        client, headers = await self._get_client()
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        resp = await client.request(
            method.upper(),
            path,
            params=clean_params or None,
            json=json_body,
            headers=headers,
        )
        if resp.status_code >= 400:
            raise X0xClientError(f"{method.upper()} {path} -> HTTP {resp.status_code}: {resp.text[:400]}")
        if not resp.content:
            return {"ok": True}
        ctype = resp.headers.get("content-type", "")
        if "application/json" in ctype or resp.text.lstrip().startswith(("{", "[")):
            return resp.json()
        return {"text": resp.text}

    async def read_sse_events(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        max_events: int = 20,
        timeout_secs: float = 1.5,
    ) -> dict[str, Any]:
        """Read a bounded snapshot of SSE events without blocking until HTTP client timeout."""
        client, base_headers = await self._get_client()
        headers = dict(base_headers)
        headers["Accept"] = "text/event-stream"
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        events: list[dict[str, Any]] = []
        timed_out = False
        cur_event: str | None = None
        cur_data: list[str] = []

        def _flush() -> None:
            nonlocal cur_event, cur_data
            if cur_event is None and not cur_data:
                return
            raw_data = "\n".join(cur_data)
            parsed: Any = raw_data
            if raw_data.lstrip().startswith(("{", "[")):
                try:
                    parsed = json.loads(raw_data)
                except json.JSONDecodeError:
                    pass
            events.append({"event": cur_event or "message", "data": parsed})
            cur_event = None
            cur_data = []

        async def _consume() -> None:
            nonlocal cur_event
            async with client.stream(
                "GET",
                path,
                params=clean_params or None,
                headers=headers,
                timeout=httpx.Timeout(timeout_secs, connect=3.0),
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise X0xClientError(f"GET {path} -> HTTP {resp.status_code}: {body[:400]}")
                async for line in resp.aiter_lines():
                    if line == "":
                        _flush()
                        if len(events) >= max_events:
                            break
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        cur_event = line[6:].strip()
                    elif line.startswith("data:"):
                        cur_data.append(line[5:].lstrip())

        try:
            await asyncio.wait_for(_consume(), timeout=timeout_secs)
        except (TimeoutError, httpx.ReadTimeout):
            timed_out = True
            _flush()
        return {"ok": True, "events": events, "count": len(events), "timed_out": timed_out}

    async def run_cli(self, *args: str, timeout: float = 30.0) -> dict[str, Any]:
        binary = shutil.which("x0x")
        if not binary:
            raise X0xClientError("x0x CLI binary not found on PATH")
        cmd = [binary]
        if self.cfg.instance_name:
            cmd.extend(["--name", self.cfg.instance_name])
        if self.cfg.x0x_api_url:
            cmd.extend(["--api", self.cfg.x0x_api_url])
        cmd.extend(args)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError as exc:
            proc.kill()
            raise X0xClientError(f"CLI command timed out: {' '.join(cmd)}") from exc
        stdout = out_b.decode("utf-8", errors="replace").strip()
        stderr = err_b.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            raise X0xClientError(f"x0x {' '.join(args)} exited {proc.returncode}: {stderr or stdout}")
        if stdout.startswith(("{", "[")):
            try:
                return json.loads(stdout)
            except json.JSONDecodeError:
                pass
        return {"ok": True, "stdout": stdout, "stderr": stderr}

    def config_file_path(self, filename: str = "config.toml") -> Path:
        if filename == "fae.toml":
            from bridge.config import default_fae_config_path
            return default_fae_config_path()
        return default_x0x_config_dir(self.cfg.instance_name) / filename

    def read_toml_config(self, filename: str = "config.toml") -> dict[str, Any]:
        path = self.config_file_path(filename)
        if not path.exists():
            return {}
        return tomllib.loads(path.read_text(encoding="utf-8"))

    def update_toml_key(self, filename: str, section: str | None, key: str, value: Any) -> Path:
        path = self.config_file_path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.read_toml_config(filename)
        target = data
        if section and section != "top_level":
            for part in section.strip("[]").split("."):
                node = target.setdefault(part, {})
                if not isinstance(node, dict):
                    raise X0xClientError(f"Section {section} is not a TOML table")
                target = node
        target[key] = value
        path.write_text(tomli_w.dumps(data), encoding="utf-8")
        return path
