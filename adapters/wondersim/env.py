"""WonderSim-specific RPC client adapter."""

from __future__ import annotations

from pathlib import Path

from robosandbox_api.base_env.rpc.client import AsyncRpcEnv, RpcEnv



class WonderSimRpcEnv(RpcEnv):
    """RPC client for WonderSim with its benchmark API reference."""

    def get_doc(self) -> str:
        """Return the user-facing WonderSim API reference."""
        path = Path(__file__).resolve().with_name("wondersim_api_spec_en.md")
        return path.read_text(encoding="utf-8")


class AsyncWonderSimRpcEnv(AsyncRpcEnv):
    """Asynchronous RPC client for WonderSim with its benchmark API reference."""

    async def get_doc(self) -> str:
        """Return the user-facing WonderSim API reference."""
        path = Path(__file__).resolve().with_name("wondersim_api_spec_en.md")
        return path.read_text(encoding="utf-8")
