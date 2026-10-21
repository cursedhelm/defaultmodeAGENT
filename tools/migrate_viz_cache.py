"""Reversibly archive old Viz caches under each agent's Viz directory.

No memory/theme files are touched. Current readers can reuse archived files.
"""
from pathlib import Path


def migrate(cache_root):
    cache_root = Path(cache_root).resolve()
    moved = []
    if not cache_root.exists():
        return moved
    for agent in sorted(cache_root.iterdir()):
        source = agent / 'viz_cache'
        target = agent / 'viz' / 'legacy'
        if not source.is_dir():
            continue
        if not source.resolve().is_relative_to(cache_root) or not target.resolve().is_relative_to(cache_root):
            raise ValueError('Viz migration path escapes the cache root')
        if target.exists():
            print(f'{agent.name}: legacy archive already exists; existing files retained')
            continue
        target.parent.mkdir(exist_ok=True)
        source.rename(target)
        moved.append(agent.name)
        print(f'{agent.name}: viz_cache -> viz/legacy')
    return moved


if __name__ == '__main__':
    migrate(Path(__file__).resolve().parents[1] / 'cache')
