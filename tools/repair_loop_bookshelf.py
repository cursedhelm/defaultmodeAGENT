"""Retry the existing attachment through the public bookshelf tool and service."""
import asyncio
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'agent'))

from bot_config import config_for_agent, config_scope
from runtime_lease import RuntimeLease
from api_client import get_embeddings
from tools.bookshelf.factory import create_bookshelf_service
from tools.bookshelf.toolset import build_bookshelf_tool_bundle
from tui.embedding_service import EmbeddingServer, check_profile
import logging
import sqlite3
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger().setLevel(logging.WARNING)


async def main():
    lease = RuntimeLease(ROOT / 'cache/LOOP/runtime.lock')
    server = EmbeddingServer()
    settings = config_for_agent('LOOP')
    try:
        try:
            print(await check_profile(settings.embedding), flush=True)
        except OSError:
            await server.start(settings.embedding, ROOT / 'cache/tui_environment/embedding_server.log')
            for _ in range(60):
                await asyncio.sleep(2)
                try:
                    result = await check_profile(settings.embedding)
                    if result['available']:
                        print(result, flush=True)
                        break
                except Exception:
                    if server.process.returncode is not None:
                        raise RuntimeError('Embedding server exited; inspect its log')
            else:
                raise RuntimeError('Embedding server readiness timed out')
        with config_scope(settings):
            service = create_bookshelf_service(ROOT / 'cache/LOOP/bookshelf', settings.bookshelf, get_embeddings,
                                              embedding_config=settings.embedding)
            book = service.repository.get_book('fdd6bae88dd2f47dfebbc72a')
            if book is None:
                raise RuntimeError('Expected stored book was not found')
            source = Path(book.source_path).read_bytes()
            markdown_hash = hashlib.sha256(Path(book.markdown_path).read_bytes()).hexdigest()
            with sqlite3.connect(service.repository.path) as connection:
                reading_state = [connection.execute('SELECT * FROM ' + table).fetchall()
                                 for table in ('reader_progress', 'reader_current', 'reading_events')]
            other = [b.model_dump(mode='json') for b in service.repository.books() if b.id != book.id]
            bundle = build_bookshelf_tool_bundle(service, 'loop', {book.source_filename: source})
            print('bookshelf_add:', await bundle.runtime['bookshelf_add']({'filename': book.source_filename}), flush=True)
            original = service.embedder
            batches = 0
            async def traced(*args, **kwargs):
                nonlocal batches
                result = await original(*args, **kwargs)
                batches += 1
                if batches % 10 == 0:
                    print(f'Embedding batches completed: {batches}', flush=True)
                return result
            service.embedder = traced
            traced.lossless_passages = True
            await service.ingest_pending()
            await service.reindex_book(book.id)
            repaired = service.repository.get_book(book.id)
            chunks = service.repository.chunks_for_book(book.id)
            passages = service.repository.get_passage_embeddings([c.id for c in chunks], *service.embedding_profile)
            assert repaired.status == 'ready', repaired.error
            assert chunks and len(passages) == len(chunks)
            for chunk in chunks:
                assert ''.join(chunk.text[p['start_char']:p['end_char']] for p in passages[chunk.id]) == chunk.text
            assert hashlib.sha256(Path(book.source_path).read_bytes()).hexdigest() == hashlib.sha256(source).hexdigest()
            assert hashlib.sha256(Path(book.markdown_path).read_bytes()).hexdigest() == markdown_hash
            assert other == [b.model_dump(mode='json') for b in service.repository.books() if b.id != book.id]
            with sqlite3.connect(service.repository.path) as connection:
                assert reading_state == [connection.execute('SELECT * FROM ' + table).fetchall()
                                         for table in ('reader_progress', 'reader_current', 'reading_events')]
            ranked = await service.search_chunks('Being in the world and the meaning of Dasein', chunks, 3)
            assert ranked and all(chunk.text for chunk, _ in ranked)
            print('Retrieval locators:', [chunk.locator for chunk, _ in ranked], flush=True)
            print({'status': repaired.status, 'chunks': len(chunks), 'passages': sum(map(len, passages.values())),
                   'markdown_bytes': Path(repaired.markdown_path).stat().st_size, 'source_preserved': True}, flush=True)
    finally:
        await server.stop()
        lease.close()


if __name__ == '__main__':
    asyncio.run(main())
