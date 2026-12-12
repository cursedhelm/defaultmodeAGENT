"""Offline display names for indexed identities, without changing memory ownership."""
import re


_HEADERS = (
    re.compile(r"^@([^\n]+?) in (?:DM|[^\n]+? #)[^\n]*? \("),
    re.compile(r"^(?:Reflections on interactions with|Thinking trace from interaction with) @([^\n]+?) \("),
    re.compile(r"^\([^\n]+?\) Grokking [^\n]+? for User @([^\n]+?) in #"),
)


def discord_user_id(identity: str) -> str | None:
    """Legacy numeric index keys belong to Discord; respect explicit namespaces."""
    identity = str(identity)
    if identity.startswith("discord:"):
        identity = identity[len("discord:"):]
    return identity if identity.isascii() and identity.isdigit() else None


def indexed_user_names(cache: dict, cached_names: dict | None = None) -> dict[str, str]:
    """Newest recognized owner header wins, with explicit cached names preferred.

    Only inspect memories assigned to this identity and only their generated
    headers. Mentions and names inside the body are not identity evidence.
    Skip UID-only headers left by previous TUI sessions.
    """
    names = {}
    memories = cache.get("memories", [])
    for identity, mids in cache.get("user_memories", {}).items():
        uid = str(identity)
        for mid in reversed(mids):
            if not isinstance(mid, int) or not 0 <= mid < len(memories):
                continue
            memory = memories[mid]
            if not isinstance(memory, str):
                continue
            match = next((m for pattern in _HEADERS if (m := pattern.match(memory))), None)
            if match:
                name = match.group(1).strip()
                if name and name not in {uid, discord_user_id(uid), f"User({uid})"}:
                    names[uid] = name
                    break
    if isinstance(cached_names, dict):
        for uid, name in cached_names.items():
            if isinstance(name, str) and name.strip() and name.strip() != str(uid):
                names[str(uid)] = name.strip()
    return names


def replace_user_mentions(content: str, names: dict[str, str]) -> str:
    """Render Discord user mentions only; leave unknown IDs/roles/channels intact."""
    return re.sub(
        r"<@!?(\d+)>",
        lambda m: "@" + (names.get(m[1]) or names.get(f"discord:{m[1]}"))
        if names.get(m[1]) or names.get(f"discord:{m[1]}") else m[0],
        content,
    )
