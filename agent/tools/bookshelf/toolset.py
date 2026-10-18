from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from api_schema import ToolSpec
from tools.bundle import AgentToolBundle

from .service import BookshelfService
from .formatting import truncate_at_boundary


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AddBookInput(ToolInput):
    filename: str | None = Field(
        default=None,
        description="Attached PDF/EPUB filename. Omit when exactly one supported file is attached.",
    )
    title: str | None = None
    author: str | None = None


class ListBooksInput(ToolInput):
    status: str | None = Field(default=None, description="Optional: ready, pending, processing, or failed.")


class BeginBookInput(ToolInput):
    book_id: str = Field(description="Stable book ID from bookshelf_list.")


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    value = model.model_json_schema()
    value.pop("title", None)
    return value


def build_bookshelf_tool_bundle(
    service: BookshelfService,
    reader_id: str,
    attachments: dict[str, bytes] | None = None,
) -> AgentToolBundle:
    files = attachments or {}

    def public_book(book) -> dict[str, Any]:
        vector_status = None
        if book.status == 'ready':
            vector_status = 'ready' if service.repository.embedding_ready(book.id, service.embedding_profile) else 'pending'
        return {
            "id": book.id, "title": book.title, "author": book.author,
            "format": book.source_format, "status": book.status,
            "chunk_count": book.chunk_count, "error": book.error,
            "embedding_status": vector_status,
            "embedding_error": book.metadata.get('embedding_error') if vector_status == 'pending' else None,
        }

    def format_book(book) -> str:
        value = public_book(book)
        lines = [
            f"**{value['title']}** — {value['author'] or 'Unknown author'}",
            f"- Book ID: `{value['id']}`",
            f"- Format: {value['format'].upper()}; status: {value['status']}; sections: {value['chunk_count']}",
        ]
        if value['error']:
            lines.append(f"- Processing error: {value['error']}")
        if value['embedding_status']:
            lines.append(f"- Search index: {value['embedding_status']}")
        if value['embedding_error']:
            lines.append(f"- Search index error: {value['embedding_error']}")
        return '\n'.join(lines)

    def quote(text: str) -> str:
        return '\n'.join(f'> {line}' for line in text.splitlines())

    async def bookshelf_status(arguments: dict):
        ToolInput.model_validate(arguments)
        status = await service.status(reader_id)
        sections = ['## Reading status']
        if status.current_book:
            sections.append(format_book(status.current_book))
            sections.append(f"Progress: {status.percent_complete:.1f}% complete. "
                            f"Next reading position: {status.current_locator or 'not available'}.")
        else:
            sections.append('No book is currently being read.')
        sections.append(f"Library: {status.available_books} ready, {status.pending_books} pending, "
                        f"{status.failed_books} failed.")
        last = status.last_read
        if last:
            sections.append(
                f"### Last section read\n\n**{last.title}** — {last.author or 'Unknown author'}\n\n"
                f"Book ID: `{last.book_id}`\n\n"
                f"Location: {last.locator}; section {last.chunk_number} of {last.chunk_count}.\n\n"
                f"Read at: {last.read_at}"
            )
            sections.append('### Source excerpt\n\n' + quote(last.excerpt))
            reflection = truncate_at_boundary(last.reflection, 250)
            sections.append('### Your reflection\n\n' + quote(reflection))
        else:
            sections.append('No sections have been read yet.')
        return '\n\n'.join(sections)

    async def bookshelf_list(arguments: dict):
        data = ListBooksInput.model_validate(arguments)
        allowed = {"ready", "pending", "processing", "failed"}
        if data.status and data.status not in allowed:
            raise ValueError(f"status must be one of {sorted(allowed)}")
        books = await asyncio.to_thread(
            service.repository.books, {data.status} if data.status else None
        )
        return '## Bookshelf\n\n' + ('\n\n'.join(format_book(book) for book in books) or 'No matching books.')

    async def bookshelf_begin(arguments: dict):
        data = BeginBookInput.model_validate(arguments)
        progress = await service.start_book(reader_id, data.book_id)
        return (f"## Reading started or resumed\n\nBook ID: `{progress.book_id}`\n\n"
                f"Status: {progress.status}. Next section: {progress.next_ordinal + 1}.")

    async def bookshelf_add(arguments: dict):
        data = AddBookInput.model_validate(arguments)
        if not files:
            raise ValueError("attach a PDF or EPUB to add it to the bookshelf")
        if data.filename is None:
            if len(files) != 1:
                raise ValueError("filename is required when multiple books are attached")
            filename = next(iter(files))
        else:
            filename = next((name for name in files if name.casefold() == data.filename.casefold()), None)
            if filename is None:
                raise ValueError(f"attached book not found: {data.filename}")
        book = await service.add_bytes(filename, files[filename], title=data.title, author=data.author)
        return '## Book added to your bookshelf\n\n' + format_book(book)

    specs = [
        ToolSpec(
            name="bookshelf_status",
            description="See reading progress, library counts, and the last section read with its source excerpt and your reflection.",
            parameters=_schema(ToolInput),
        ),
        ToolSpec(
            name="bookshelf_list",
            description="List this agent's local books and stable IDs.",
            parameters=_schema(ListBooksInput),
        ),
        ToolSpec(
            name="bookshelf_begin",
            description="Ask this agent to begin or resume a ready book from its own bookshelf.",
            parameters=_schema(BeginBookInput),
        ),
    ]
    runtime = {
        "bookshelf_status": bookshelf_status,
        "bookshelf_list": bookshelf_list,
        "bookshelf_begin": bookshelf_begin,
    }
    if files:
        specs.append(ToolSpec(
            name="bookshelf_add",
            description="Add an attached PDF or EPUB to this agent's private bookshelf for background reading.",
            parameters=_schema(AddBookInput),
        ))
        runtime["bookshelf_add"] = bookshelf_add
    return AgentToolBundle(specs=specs, runtime=runtime)
