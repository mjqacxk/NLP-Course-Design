import asyncio

import pytest

from research.local_reproduction_client import ENTITY_SCHEMA, KEYWORD_SCHEMA
from research.local_reproduction_client_v2 import LocalModelSession


def test_relationship_query_stays_keyword_role_and_extraction_stays_extraction(tmp_path):
    client = LocalModelSession(tmp_path)
    schemas = []

    def chat(messages, *, schema, max_tokens):
        schemas.append(schema)
        return '{}'

    client.chat = chat
    asyncio.run(client.llm('high_level_keywords and low_level_keywords. User Query: What relationships connect these entities?',
                           response_format={'type': 'json_object'}))
    asyncio.run(client.llm('entities and relationships from ---Input Text---', response_format={'type': 'json_object'}))
    assert schemas == [KEYWORD_SCHEMA, ENTITY_SCHEMA]
    with pytest.raises(ValueError, match='Unrecognized structured'):
        asyncio.run(client.llm('Unknown structured task', response_format={'type': 'json_object'}))
