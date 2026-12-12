"""Surface capability selection; compatibility lives at the adapter boundary."""
def gateway_for(runtime):
    gateway = getattr(runtime, 'surface_gateway', None)
    if gateway is None:
        if not hasattr(runtime, 'get_channel'):
            from interactions import UnsupportedCapability
            raise UnsupportedCapability('Host must supply a SurfaceGateway for proactive interaction')
        # Existing Discord hosts/tests can be upgraded lazily. Shared processors
        # never inspect SDK channel/member objects themselves.
        from .discord_surfaces import DiscordSurfaces
        gateway = DiscordSurfaces(runtime)
        runtime.surface_gateway = gateway
    return gateway
