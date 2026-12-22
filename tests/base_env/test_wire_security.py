"""Wire decoding and transport limits that must hold before authentication."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import pytest
import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from robosandbox_api import ErrorCode, SandboxError, connect_rpc_async
from robosandbox_api.base_env.rpc import (
    MessageType,
    RpcConfig,
    RpcEnvServer,
    RpcFrame,
    ServerConfig,
    decode_frame,
    encode_frame,
)
from tests.fake_env import FakeRobotEnv


class _MkdirOnUnpickle:
    def __init__(self, path: Path) -> None:
        self.path = str(path)

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (os.mkdir, (self.path,))


def _raw_frame(value: Any, *, message_type: str = "health", message_id: str = "m-1") -> bytes:
    return msgpack.packb(
        {"message_type": message_type, "message_id": message_id, "payload": {"x": value}},
        use_bin_type=True,
    )


def _pickle_value(marker: Path) -> dict[bytes, Any]:
    return {
        b"nd": True,
        b"kind": b"O",
        b"type": "|O",
        b"shape": [1],
        b"data": pickle.dumps(_MkdirOnUnpickle(marker)),
    }


def test_decode_rejects_pickle_and_non_numeric_arrays(tmp_path: Path) -> None:
    marker = tmp_path / "unpickled"
    bad_values = {
        "pickle": _pickle_value(marker),
        "object buffer": {b"nd": True, b"kind": b"", b"type": "|O", b"shape": [2], b"data": b"\x01" * 16},
        "structured": {b"nd": True, b"kind": b"V", b"type": [["a", "|O"]], b"shape": [1], b"data": b"\x00" * 8},
        "unicode": {b"nd": True, b"kind": b"", b"type": "<U2", b"shape": [1], b"data": b"\x00" * 8},
        "length mismatch": {b"nd": True, b"kind": b"", b"type": "<f4", b"shape": [4], b"data": b"\x00" * 8},
        "negative shape": {b"nd": True, b"kind": b"", b"type": "<f4", b"shape": [-1], b"data": b""},
        "scalar mismatch": {b"nd": False, b"type": "<f8", b"data": b"\x00" * 4},
    }
    for label, value in bad_values.items():
        with pytest.raises(SandboxError) as exc:
            decode_frame(_raw_frame(value))
        assert exc.value.code is ErrorCode.INVALID_FRAME, label
    assert not marker.exists()


def test_numeric_values_round_trip() -> None:
    payload = {
        "f32": np.arange(12, dtype=np.float32).reshape(3, 4),
        "u8": np.full((2, 2, 3), 200, dtype=np.uint8),
        "bool": np.array([True, False]),
        "c64": np.array([1 + 2j], dtype=np.complex64),
        "empty": np.zeros((0, 3), dtype=np.float64),
        "scalar": np.float32(1.5),
        "int_scalar": np.int32(-7),
        "py_complex": 3 - 4j,
    }
    frame = decode_frame(encode_frame(RpcFrame(message_type="take_action", request_id="r", payload=payload)))
    for key, value in payload.items():
        got = frame.payload[key]
        np.testing.assert_array_equal(got, value)
        if isinstance(value, (np.ndarray, np.generic)):
            assert got.dtype == value.dtype and np.shape(got) == np.shape(value), key


def test_encode_rejects_non_numeric_arrays() -> None:
    frame = RpcFrame(message_type="take_action", request_id="r", payload={"x": np.array(["a"])})
    with pytest.raises(SandboxError) as exc:
        encode_frame(frame)
    assert exc.value.code is ErrorCode.INVALID_FRAME


def test_client_message_limit_is_large_and_finite() -> None:
    url = "ws://127.0.0.1"
    assert RpcConfig(url).max_message_bytes == 1024**3
    for invalid in (0, -1, None, True, float("inf")):
        with pytest.raises(ValueError, match="max_message_bytes"):
            RpcConfig(url, max_message_bytes=invalid)


@pytest.mark.asyncio
async def test_client_message_limit_applies_to_handshake_and_observations() -> None:
    class CameraEnv(FakeRobotEnv):
        def _build_obs(self, idx: int) -> dict[str, Any]:
            obs = super()._build_obs(idx)
            obs["vision"]["cam_head"]["color"] = np.zeros((768, 1024, 3), dtype=np.uint8)
            return obs

    backend = CameraEnv()
    server = RpcEnvServer(backend, ServerConfig(port=0))
    await server.start()
    try:
        async with connect_rpc_async(server.url) as env:
            await env.create_session(tasks="align_blocks")
            await env.reset()
            obs = (await env.get_obs())["observations"][0]
            assert obs["vision"]["cam_head"]["color"].shape == (768, 1024, 3)
            await env.close_session()

        async with connect_rpc_async(server.url, max_message_bytes=64 * 1024) as env:
            await env.create_session(tasks="align_blocks")
            assert "observations" not in await env.reset()
            with pytest.raises(SandboxError, match="max_message_bytes=65536") as err:
                await env.get_obs()
            assert err.value.code is ErrorCode.CAPACITY_EXCEEDED
            assert not err.value.retryable

        async with connect_rpc_async(server.url, max_message_bytes=4 * 1024**2) as env:
            await env.create_session(tasks="align_blocks", force=True)
            await env.reset()
            assert (await env.get_obs())["observations"]

        with pytest.raises(SandboxError, match="max_message_bytes=32") as err:
            async with connect_rpc_async(server.url, max_message_bytes=32, max_connect_attempts=1):
                pytest.fail("oversized handshake was accepted")
        assert err.value.code is ErrorCode.CAPACITY_EXCEEDED
    finally:
        await server.stop()
        backend.close()


@pytest.mark.asyncio
async def test_server_rejects_malicious_frames_before_auth(tmp_path: Path) -> None:
    marker = tmp_path / "server-unpickled"
    server = RpcEnvServer(
        FakeRobotEnv(),
        ServerConfig(host="127.0.0.1", port=0, auth_token="ctrl", max_message_bytes=64 * 1024),
    )
    await server.start()
    try:
        async with websockets.connect(server.url) as ws:
            await ws.send(_raw_frame(_pickle_value(marker)))
            reply = decode_frame(await ws.recv())
            assert reply.message_type == MessageType.ERROR.value
            assert reply.payload["code"] == ErrorCode.INVALID_FRAME.value

            # A non-ASCII token is an ordinary authentication failure.
            await ws.send(
                encode_frame(
                    RpcFrame(
                        message_type=MessageType.HELLO.value,
                        request_id="h-1",
                        payload={"auth_token": "токен"},
                    )
                )
            )
            reply = decode_frame(await ws.recv())
            assert reply.payload["code"] == ErrorCode.UNAUTHORIZED.value
        assert not marker.exists()

        # Frames above max_message_bytes close the connection.
        async with websockets.connect(server.url, max_size=None) as ws:
            await ws.send(b"\x00" * (128 * 1024))
            with pytest.raises(ConnectionClosed):
                await ws.recv()

        # Browser-originated handshakes are refused.
        with pytest.raises(InvalidStatus):
            async with websockets.connect(server.url, origin="http://evil.example"):
                pass

        # The server keeps serving authenticated clients.
        async with connect_rpc_async(server.url, auth_token="ctrl") as env:
            assert (await env.health())["ok"] is True
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_client_rejects_malicious_server_reply(tmp_path: Path) -> None:
    marker = tmp_path / "client-unpickled"

    async def _evil_server(ws: Any) -> None:
        async for raw in ws:
            request_id = decode_frame(raw).request_id
            await ws.send(
                _raw_frame(
                    _pickle_value(marker),
                    message_type=MessageType.HELLO_ACK.value,
                    message_id=request_id,
                )
            )

    async with websockets.serve(_evil_server, "127.0.0.1", 0) as evil:
        port = evil.sockets[0].getsockname()[1]
        client = connect_rpc_async(f"ws://127.0.0.1:{port}", max_connect_attempts=1)
        with pytest.raises(SandboxError) as err:
            await client.connect()
        assert err.value.code == ErrorCode.CONNECT_FAILED
        await client.close()
    assert not marker.exists()
