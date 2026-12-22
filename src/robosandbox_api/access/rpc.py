"""WebSocket binding for an exam link. Target identifiers come from the grant."""

from __future__ import annotations

from ..base_env.rpc.client import (
    AsyncRpcEnv,
    RpcConfig,
    RpcEnv,
    _decode_payload_images,
)
from ..base_env.rpc.wire import MessageType
from ..base_env.session import late_action_result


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

    async def call_async(self, method, payload, *, on_result=None):
        if method == "recover_action":
            return await self.client.recover_action(**payload)
        token = None
        if on_result is not None:
            token = late_action_result.set(
                lambda raw: on_result(_decode_payload_images(raw))
            )
        try:
            reply = await self.client._request(MessageType(method), payload)
            return _decode_payload_images(reply.payload)
        finally:
            if token is not None:
                late_action_result.reset(token)

    def call(self, method, payload):
        return self.sync._run(self.call_async(method, payload))

    def close(self):
        self.sync.close()

    async def close_async(self):
        await self.client.close()
