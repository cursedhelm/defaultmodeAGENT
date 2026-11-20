"""Exclusive OS lease for a profile's writable runtime, released on process exit."""
import os
from pathlib import Path


def _sleeping_message(path):
    """A sleep run holds the agent's lease while it trains; say so instead of blaming a host."""
    import json
    marker = path.parent / 'sleeptime' / 'sleep.json'
    try:
        data = json.loads(marker.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return (f"{path.parent.name} is sleeping (run {data.get('run_id')}, stage {data.get('stage')}, "
            f"since {data.get('started')}). Wait for it to finish or cancel it with "
            f"dmn {path.parent.name} --sleep cancel.")


class RuntimeLease:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR, 0o600), 'r+b')
        try:
            if os.fstat(self.file.fileno()).st_size == 0:
                self.file.write(b'\0')
                self.file.flush()
            self.file.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.file.close()
            raise RuntimeError(_sleeping_message(path) or
                               'This agent already has a writable runtime. Disconnect Chat or stop Discord first.') from exc

    def close(self):
        if not self.file.closed:
            self.file.close()

    def __del__(self):
        if hasattr(self, 'file'):
            self.close()
