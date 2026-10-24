"""Install a small per-user launcher pointing at this checkout and its interpreter."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

MARKER = 'defaultMODE managed CLI launcher'


def launcher(python, entry):
    # cmd expands percent signs even inside quotes; reject unusual unsupported paths.
    if any(c in str(python) + str(entry) for c in '%\r\n"'):
        raise ValueError('Launcher paths cannot contain percent signs, quotes or newlines')
    return f'@echo off\r\nrem {MARKER}\r\n"{python}" "{entry}" %*\r\nexit /b %errorlevel%\r\n'


def user_path():
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as key:
        try:
            return winreg.QueryValueEx(key, 'Path')
        except FileNotFoundError:
            return '', winreg.REG_EXPAND_SZ


def contains_path(value, path):
    target = os.path.normcase(str(path).rstrip('\\/'))
    return any(os.path.normcase(os.path.expandvars(p.strip().strip('"')).rstrip('\\/')) == target for p in value.split(';'))


def main():
    parser = argparse.ArgumentParser(description='Install dmn for the current user; no admin or venv activation needed')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--bin', type=Path, default=Path.home() / '.local' / 'bin')
    parser.add_argument('--python', type=Path, help='Interpreter containing application requirements')
    parser.add_argument('--no-path', action='store_true', help='Write launcher without changing user PATH')
    args = parser.parse_args()
    if os.name != 'nt':
        parser.error('This installer currently targets Windows')
    root = Path(__file__).resolve().parent
    python = (args.python or root / '.venv' / 'Scripts' / 'python.exe').resolve()
    if not python.is_file():
        parser.error(f'Python interpreter missing: {python}')
    destination = args.bin.expanduser().resolve()
    path = destination / 'dmn.cmd'
    command = launcher(python, root / 'run_cli.py')
    if path.exists() and MARKER not in path.read_text(encoding='utf-8', errors='replace'):
        parser.error(f'Existing unowned launcher at {path}; choose --bin DIRECTORY')
    found = shutil.which('dmn')
    if found and Path(found).resolve() != path:
        parser.error(f'An existing dmn command resolves to {found}; resolve the name conflict before installing')
    old_path, kind = user_path() if not args.no_path else ('', None)
    add_path = not args.no_path and not contains_path(old_path, destination)
    print(json.dumps({'launcher': str(path), 'python': str(python), 'entry': str(root / 'run_cli.py'),
        'add_user_path_entry': str(destination) if add_path else None, 'dry_run': args.dry_run}, indent=2))
    if args.dry_run:
        print(command)
        return 0
    destination.mkdir(parents=True, exist_ok=True)
    # Replacing our own wrapper is safe; never overwrite an unrelated dmn executable.
    path.write_bytes(command.encode('utf-8'))
    if add_path:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment', 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, 'Path', 0, kind, old_path.rstrip(';') + (';' if old_path else '') + str(destination))
        import ctypes
        # Notify Explorer and newly launched terminals about the user environment change.
        ctypes.windll.user32.SendMessageTimeoutW(0xffff, 0x001A, 0, 'Environment', 2, 5000, None)
    print('Installed. Open a new terminal, then run dmn --list.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
