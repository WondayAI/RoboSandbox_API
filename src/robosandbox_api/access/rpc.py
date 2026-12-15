"""WebSocket binding for an exam link. Target identifiers come from the grant."""

from __future__ import annotations

from ..base_env.rpc.client import AsyncRpcEnv, RpcConfig, RpcEnv, _decode_payload_images
from ..base_env.rpc.wire import MessageType


class Remote:
    def __init__(self, auth, *, asynchronous=False):
        config = RpcConfig(auth.endpoint)
        self.sync = None if asynchronous else RpcEnv(config)
        self.client = self.sync._async if self.sync else AsyncRpcEnv(config)
        self.client._session_token = auth.token

    async def open(self):
        ack = await self.client.connect()
        return _decode_payload_images(ack["linked"])

    def connect(self):
        return self.sync._run(self.open())

    async def call_async(self, method, payload):
        reply = await self.client._request(MessageType(method), payload)
        return _decode_payload_images(reply.payload)

    def call(self, method, payload):
        return self.sync._run(self.call_async(method, payload))

    def close(self):
        self.sync.close()

    async def close_async(self):
        await self.client.close()
