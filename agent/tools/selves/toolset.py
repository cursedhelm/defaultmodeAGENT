from __future__ import annotations

import asyncio
import re
import threading

from api_schema import ToolSpec
from pydantic import BaseModel, ConfigDict, Field
from tokenizer import count_tokens
from tools.bundle import AgentToolBundle


class ReviseSelfInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    markdown: str = Field(description='Complete revised first-person relational self. Use @names, never user IDs. May add, merge, revise or remove statements. Empty text clears the self.')
    reason: str = Field(min_length=1, max_length=1000)


def build_self_tool_bundle(repository, document, token_limit, render, committed, *, episode_id=None):
    lock = threading.Lock()
    state = {'written': False}

    def write(arguments):
        data = ReviseSelfInput.model_validate(arguments)
        markdown = render(data.markdown).strip()
        if count_tokens(markdown) > token_limit:
            raise ValueError(f'Self document must contain at most {token_limit} tokens')
        if '<think' in markdown.lower() or '<!-- relational-self' in markdown:
            raise ValueError('Write only the self description, without reasoning or storage headers')
        if re.search(r'<@!?\d+>|\bdiscord:\d+', markdown):
            raise ValueError('Use the resolved @names from context instead of user IDs')
        with lock:
            if state['written']:
                raise ValueError('Only one self revision is allowed per consolidation episode')
            updated = repository.replace(document.owner_key, markdown, document.revision, episode_id=episode_id)
            state['written'] = True
            committed(updated, data.reason)
            return {'updated': True}

    async def revise(arguments):
        # Handlers may run on Discord's API worker loop, not the host loop.
        return await asyncio.to_thread(write, arguments)

    return AgentToolBundle(
        specs=[ToolSpec(name='self_revise', description='Persist a complete revision of your current relational self for the selected @name. Do not call if no revision is warranted. Printed JSON does not edit the document.', parameters=ReviseSelfInput.model_json_schema())],
        runtime={'self_revise': revise},
    )
