"""Run the local browser operator interface: python run_web.py."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'agent'))


def main():
    os.chdir(ROOT)
    import uvicorn
    from bot_config import config
    uvicorn.run('gui.app:app', host=config.web.host, port=config.web.port, workers=1)


if __name__ == '__main__':
    main()
