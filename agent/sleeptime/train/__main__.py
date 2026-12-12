"""Native GPU worker, run under .venv-train: same command line and @@RESULT contract as trainer.py.

  .venv-train\\Scripts\\python.exe -I agent\\sleeptime\\train\\__main__.py train --method dpo --base REPO
      --data FILE --out DIR --settings JSON [--eval-data FILE] [--no-save]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Before torch loads: long, varied sequences fragment the CUDA cache (3.7 GB reserved
# but unusable in the first bake's out-of-memory); expandable segments avoid that.
os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')

# Run as a script under -I: make `sleeptime` importable without letting the bot's
# top-level modules (agent/*.py) shadow installed packages, hence append, not insert.
sys.path.append(str(Path(__file__).resolve().parents[2]))

RESULT_PREFIX = '@@RESULT '
# -I ignores PYTHONIOENCODING, and Windows pipes default to cp1252: log lines with
# non-ASCII text (memory snippets, symbols) would crash the worker.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description='native sleep-time trainer')
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('train')
    fit.add_argument('--method', choices=['sft', 'dpo'], required=True)
    fit.add_argument('--base', required=True)
    fit.add_argument('--data', type=Path, required=True)
    fit.add_argument('--out', type=Path, required=True)
    fit.add_argument('--settings', required=True)
    fit.add_argument('--eval-data', type=Path)
    fit.add_argument('--no-save', action='store_true')
    put = commands.add_parser('export')
    put.add_argument('--base', required=True)
    put.add_argument('--adapter', type=Path)
    put.add_argument('--out', type=Path, required=True)
    put.add_argument('--quant', default='q4_k_m')
    put.add_argument('--max-seq-length', type=int, default=8192)  # accepted for CLI parity; unused
    put.add_argument('--revision')
    put.add_argument('--llama-cpp', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'export':
        from sleeptime.train.export import export
        result = export(args.base, args.adapter, args.out, args.quant, args.llama_cpp, args.revision)
    else:
        from sleeptime.train.loop import Trainer
        trainer = Trainer(args.method, args.base, args.out, json.loads(args.settings))
        result = trainer.train(args.data, args.eval_data, save=not args.no_save)
    print(RESULT_PREFIX + json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr, flush=True)
        raise
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # skip CUDA teardown at exit (findings: Windows lessons)
