"""Configuration resolution for x0x-Fae (~/.x0x/plugins/fae.toml & OS x0x paths)."""

from __future__ import annotations

import os
import platform
import tomllib
from pathlib import Path
from typing import Any, Literal

import tomli_w
from pydantic import BaseModel, Field


def default_x0x_home() -> Path:
    env_home = os.environ.get("X0X_HOME")
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".x0x"


def default_x0x_data_dir(instance: str | None = None) -> Path:
    suffix = f"-{instance}" if instance else ""
    system = platform.system()
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / f"x0x{suffix}"
    if system == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / f"x0x{suffix}"
    xdg = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return xdg / f"x0x{suffix}"


def default_x0x_config_dir(instance: str | None = None) -> Path:
    suffix = f"-{instance}" if instance else ""
    system = platform.system()
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / f"x0x{suffix}"
    if system == "Windows":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        return base / f"x0x{suffix}"
    xdg = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return xdg / f"x0x{suffix}"


class FaeConfig(BaseModel):
    enabled: bool = True
    name: str = "Fae"
    trigger_mode: Literal["push_to_talk", "wake_word", "always_listening"] = "push_to_talk"
    wake_word: str = "hey fae"
    backend: Literal["transformers", "vllm", "mlx", "mock"] = "transformers"
    model: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    adapter_path: str | None = None
    quantized_model_path: str | None = None
    mlx_model_path: str | None = None
    mlx_step: int = Field(default=7, ge=1, le=7)
    mlx_talker_bits: Literal[0, 4, 8] = 8
    mlx_first_chunk_frames: int = Field(default=6, ge=4, le=300)
    mlx_code2wav_sliding_window: int = Field(default=72, ge=16, le=512)
    mlx_idle_ack_enabled: bool = True
    mlx_idle_ack_delay_ms: float = 400.0
    mlx_concise_prompt: bool = True
    mlx_prewarm_kv_cache: bool = True
    mlx_streaming_aut: bool = True
    vllm_base_url: str = "http://127.0.0.1:8910/v1"
    speaker: Literal["Chelsie", "Ethan", "Aiden"] = "Chelsie"
    sample_rate_in: int = 16000
    sample_rate_out: int = 24000
    input_device: str | None = None
    output_device: str | None = None
    barge_in_enabled: bool = True
    vad_aggressiveness: int = Field(default=2, ge=0, le=3)
    socket_path: str = Field(default_factory=lambda: str(default_x0x_home() / "plugins" / "fae" / "fae.sock"))
    pid_path: str = Field(default_factory=lambda: str(default_x0x_home() / "plugins" / "fae" / "fae.pid"))
    instance_name: str | None = None
    x0x_api_url: str | None = None
    x0x_api_token: str | None = None
    diary_store_name: str = "fae.diary"
    diary_store_topic: str = "fae.diary.v1"
    circle_group_id: str | None = None
    circle_group_name: str = "the-fae"
    circle_topic: str = "fae.circle.v1"
    confirm_destructive: bool = True


def default_fae_config_path() -> Path:
    return default_x0x_home() / "plugins" / "fae.toml"


def load_fae_config(path: Path | None = None) -> FaeConfig:
    cfg_path = path or default_fae_config_path()
    if not cfg_path.exists():
        return FaeConfig()
    data: dict[str, Any] = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    if "fae" in data and isinstance(data["fae"], dict):
        data = data["fae"]
    elif "personal_helper" in data and isinstance(data["personal_helper"], dict):
        data = data["personal_helper"]
    return FaeConfig.model_validate(data)


def save_fae_config(cfg: FaeConfig, path: Path | None = None) -> Path:
    cfg_path = path or default_fae_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in cfg.model_dump().items() if v is not None}
    cfg_path.write_text(tomli_w.dumps(payload), encoding="utf-8")
    return cfg_path
