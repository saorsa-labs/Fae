"""x0x-Fae local Speech-to-Speech personal assistant and cooperative Fae circle."""

from bridge.config import FaeConfig, load_fae_config, save_fae_config
from bridge.tool_executor import X0xToolExecutor, extract_tool_calls, strip_tool_calls
from bridge.x0x_client import X0xClient

__all__ = [
    "FaeConfig",
    "X0xClient",
    "X0xToolExecutor",
    "extract_tool_calls",
    "load_fae_config",
    "save_fae_config",
    "strip_tool_calls",
]
