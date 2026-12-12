"""Audit the real YouTube scraper/compressor and URL context builder, without a bot."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'agent'))

from tools import webSCRAPE as scraper
from tools.chronpression import chronomic_filter
from tokenizer import count_tokens
from agent_core import _build_url_context
from bot_config import config, config_for_agent, config_scope


def strength(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError('compression must be between 0 and 1')
    return number


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def nonnegative(value):
    import math
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError('must be finite and nonnegative')
    return number


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('url', nargs='?', help='YouTube URL using the agent scraper')
    cli.add_argument('--replay', type=Path, help='Previous audit directory; tune without fetching YouTube again')
    cli.add_argument('--out', type=Path, help='New output directory; defaults to cache/chronpression_audit/<timestamp>')
    cli.add_argument('--bot', help='Load this agent\'s conversation URL-context cap, e.g. LOOP')
    cli.add_argument('--compression', type=strength, help='Override adaptive strength; 0 bypasses chronpression')
    cli.add_argument('--fuzzy', type=nonnegative, default=1.0)
    cli.add_argument('--horizon', type=positive, default=6)
    cli.add_argument('--chunk-chars', type=positive, default=scraper.CHUNK_TARGET_CHARS)
    cli.add_argument('--transcript-tokens', type=positive, default=scraper.MAX_TRANSCRIPT_TOKENS)
    cli.add_argument('--context-tokens', type=positive, help='Override the final wrapped URL-entry cap')
    cli.add_argument('--print-context', action='store_true', help='Print the complete final URL block to stdout')
    return cli


def stats(text):
    return {'characters': len(text), 'words': len(text.split()), 'tokens': count_tokens(text)}


def replay_result(previous, compressed, target):
    """Reuse saved metadata, rebuilding the transcript with the scraper's own cap."""
    result = deepcopy(previous)
    marker = '\n\n---\nTranscript:\n'
    prefix, found, remainder = result['content'].partition(marker)
    if not found:
        raise ValueError('Saved scraper result has no transcript to replay')
    suffix = ''
    for thumbnail_marker in ('\n\n[Thumbnail URL:', '\n\n[Thumbnail:'):
        location = remainder.rfind(thumbnail_marker)
        if location >= 0:
            suffix = remainder[location:]
            break
    result['content'] = prefix + marker + scraper.truncate_middle_tokens(compressed, target) + suffix
    return result


async def audit(args):
    settings = config_for_agent(args.bot) if args.bot else None
    context_cap = args.context_tokens or (settings or config).conversation.web_content_truncation_length
    captured, passes = [], []
    original_parallel = scraper.parallel_compress

    def tuned_filter(text, compression=.5, fuzzy_strength=1., horizon=6, **kwargs):
        started = time.perf_counter()
        try:
            result = chronomic_filter(text, compression=compression,
                                     fuzzy_strength=fuzzy_strength, horizon=args.horizon, **kwargs)
        except Exception as exc:
            passes.append({'error': str(exc), 'seconds': time.perf_counter() - started})
            raise
        elapsed = time.perf_counter() - started
        passes.append({'input': stats(text), 'output': stats(result),
                       'seconds': elapsed})
        return result

    async def observed_compress(text, compression=.5, fuzzy_strength=1.):
        selected = args.compression if args.compression is not None else compression
        started = time.perf_counter()
        # Directly return full input on bypass: avoid the chunker's whitespace cleanup.
        result, succeeded = (text, True) if selected == 0 else await original_parallel(
            text, compression=selected, fuzzy_strength=args.fuzzy)
        captured.append({'raw': text, 'compressed': result, 'strength': selected,
                         'pipeline_strength': compression, 'succeeded': succeeded,
                         'seconds': time.perf_counter() - started})
        return result, succeeded

    started = time.perf_counter()
    with patch.object(scraper, 'parallel_compress', observed_compress), \
         patch.object(scraper, 'chronomic_filter', tuned_filter), \
         patch.object(scraper, 'CHUNK_TARGET_CHARS', args.chunk_chars), \
         patch.object(scraper, 'MAX_TRANSCRIPT_TOKENS', args.transcript_tokens):
        if args.replay:
            directory = args.replay.resolve()
            previous = json.loads((directory / 'scraper_result.json').read_text(encoding='utf-8'))
            raw = (directory / 'raw_transcript.txt').read_text(encoding='utf-8')
            quality = scraper.transcript_quality(raw)
            automatic = scraper.get_compression_for_target(count_tokens(raw), args.transcript_tokens)
            if quality < .7:
                automatic = min(automatic + .05, scraper.MAX_COMPRESSION)
            compressed, _ = await observed_compress(raw, automatic)
            result = replay_result(previous, compressed, args.transcript_tokens)
        else:
            result = await scraper.scrape_webpage(args.url)
    duration = time.perf_counter() - started
    if settings:
        with config_scope(settings):
            context, errors, images = _build_url_context([result], context_cap)
    else:
        context, errors, images = _build_url_context([result], context_cap)
    output = args.out or ROOT / 'cache/chronpression_audit' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory is not empty; choose a new --out directory')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'scraper_result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    (output / 'scraper_content.txt').write_text(result['content'], encoding='utf-8')
    (output / 'agent_url_context.txt').write_text(context, encoding='utf-8')
    report = {'url': result['url'], 'title': result['title'], 'content_type': result['content_type'],
              'tokenizer': 'cl100k_base (the framework tokenizer, not necessarily the chat model tokenizer)',
              'scope': 'URL text block for normal chat; excludes history, memories, system prompt and platform sanitization',
              'replay': str(args.replay) if args.replay else None, 'bot': args.bot,
              'parameters': {'requested_compression': args.compression, 'fuzzy': args.fuzzy,
                             'horizon': args.horizon, 'chunk_chars': args.chunk_chars,
                             'transcript_cap': args.transcript_tokens, 'url_entry_cap': context_cap},
              'elapsed_seconds': duration, 'scraper_content': stats(result['content']),
              'agent_url_context': stats(context), 'context_errors': errors, 'images': images,
              'chronpression_passes': passes, 'transcript_available': bool(captured)}
    if captured:
        capture = captured[0]
        (output / 'raw_transcript.txt').write_text(capture['raw'], encoding='utf-8')
        (output / 'compressed_transcript.txt').write_text(capture['compressed'], encoding='utf-8')
        capped = scraper.truncate_middle_tokens(capture['compressed'], args.transcript_tokens)
        (output / 'capped_transcript.txt').write_text(capped, encoding='utf-8')
        before, after = stats(capture['raw']), stats(capture['compressed'])
        report.update(raw_transcript=before, compressed_transcript=after, capped_transcript=stats(capped),
                      selected_compression=capture['strength'], adaptive_compression=capture['pipeline_strength'],
                      compression_seconds=capture['seconds'],
                      chronpression_seconds=sum(item['seconds'] for item in passes),
                      compression_succeeded=capture['succeeded'] and not any('error' in item for item in passes),
                      tokens_retained=after['tokens'] / max(1, before['tokens']))
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Audit saved: {output}', file=sys.stderr)
    if captured:
        print(f"Transcript tokens: {report['raw_transcript']['tokens']} -> {report['compressed_transcript']['tokens']} "
              f"-> {report['capped_transcript']['tokens']} after scraper cap; "
              f"final URL context: {report['agent_url_context']['tokens']}", file=sys.stderr)
        print(f"Compression: {report['selected_compression']:.3f}; {report['compression_seconds']:.3f}s", file=sys.stderr)
    else:
        print('No transcript was extracted. See scraper_result.json and logged extraction errors.', file=sys.stderr)
    if args.print_context:
        print(context)
    return 0 if captured and not errors and report['compression_succeeded'] else 2


def main():
    cli = parser()
    args = cli.parse_args()
    if bool(args.url) == bool(args.replay):
        cli.error('provide exactly one YouTube URL or --replay directory')
    if args.url and not scraper.is_youtube_url(args.url)[0]:
        cli.error('URL must be recognized by the existing agent YouTube extractor')
    logging.basicConfig(level=logging.WARNING)
    try:
        return asyncio.run(audit(args))
    except (ValueError, OSError) as exc:
        print(f'Audit failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
