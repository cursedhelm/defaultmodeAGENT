"""Opt-in cross-platform forwarding with explicit endpoints and durable origins.

No platform is connected or route enabled by this module. Hosts register their
already-authorized delivery transports and choose routes in InteractionConfig.
"""
from __future__ import annotations
from interactions import Output
from delivery import deliver


class InteractionBridge:
    def __init__(self, routes=()):
        self.routes = tuple(routes)
        self.endpoints = {}

    def register(self, platform, runtime, transport):
        if platform in self.endpoints:
            raise ValueError(f'Bridge endpoint already registered: {platform}')
        if not getattr(getattr(transport, 'capabilities', None), 'delivery_ids', False):
            raise ValueError('Bridging requires a transport with delivery IDs')
        self.endpoints[platform] = (runtime, transport)

    async def forward(self, message):
        if message.kind != 'utterance' or message.source_platform:
            return []
        origin_runtime = self.endpoints.get(message.platform, (None, None))[0]
        if origin_runtime is None:
            raise ValueError('Bridge source endpoint is not registered')
        source_ledger = getattr(origin_runtime, 'delivery_ledger', None)
        if source_ledger and source_ledger.origin_for(message.platform, message.id):
            return []
        receipts = []
        for route in self.routes:
            if (route.source_platform, route.source_surface) != (message.platform, message.channel_id):
                continue
            if message.is_dm and not route.include_private:
                continue
            if message.author_is_bot and not route.include_agents:
                continue
            if (route.target_platform, route.target_surface) == (message.platform, message.channel_id):
                continue
            endpoint = self.endpoints.get(route.target_platform)
            if endpoint is None:
                raise ValueError(f'Bridge destination is not registered: {route.target_platform}')
            runtime, transport = endpoint
            if not getattr(runtime, 'delivery_ledger', None):
                raise ValueError('Bridge destination requires a durable delivery ledger')
            output = Output(route.target_surface, f'[{message.author_name} via {message.platform}]\n{message.content}',
                idempotency_key=f'bridge:{message.platform}:{message.channel_id}:{message.id}:{route.target_platform}:{route.target_surface}',
                source_platform=message.platform, source_message_id=message.id)
            receipt = await deliver(runtime, transport, output)
            runtime.delivery_ledger.record_origin(receipt, message.platform, message.id)
            receipts.append(receipt)
        return receipts
