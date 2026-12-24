"""Versioned explicit role routing, preserving the first frozen preflight client."""

import asyncio

from research.local_reproduction_client import ENTITY_SCHEMA, KEYWORD_SCHEMA, LocalReproductionClient


class LocalModelSession(LocalReproductionClient):
    async def llm(self, prompt, system_prompt=None, history_messages=None, **kwargs):
        messages = ([{'role': 'system', 'content': system_prompt}] if system_prompt else [])
        messages += list(history_messages or []) + [{'role': 'user', 'content': prompt}]
        combined = (system_prompt or '') + '\n' + prompt
        schema = None
        if kwargs.get('response_format') or kwargs.get('keyword_extraction'):
            if kwargs.get('keyword_extraction') or ('high_level_keywords' in combined and 'low_level_keywords' in combined and '---Input Text---' not in combined):
                schema = KEYWORD_SCHEMA
            elif '---Input Text---' in combined and ('entities' in combined or 'relationships' in combined):
                schema = ENTITY_SCHEMA
            else:
                raise ValueError('Unrecognized structured LightRAG role; explicit schema adapter required')
        return await asyncio.to_thread(self.chat, messages, schema=schema, max_tokens=3072 if schema == ENTITY_SCHEMA else 1024)
