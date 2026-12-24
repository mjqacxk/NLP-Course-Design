"""Resolve explicit English initialism questions from exact original text."""

import re
import unicodedata


def requested_initialism(question):
    question = unicodedata.normalize('NFKC', question).strip().rstrip('？?。.!！').strip()
    match = re.fullmatch(r'(?:请问\s*)?([A-Z]{2,8})\s*(?:的)?\s*英文全称(?:是什么|是|叫什么)?', question)
    if not match:
        match = re.fullmatch(r'(?i:what does)\s+([A-Z]{2,8})\s+(?i:stand for)', question)
    return match[1] if match else None


def original_expansions(text, initialism):
    """Require a literal parenthetical definition and matching word initials."""
    text = unicodedata.normalize('NFKC', re.sub(r'\[SOURCE[^\]]*\]', '', text))
    word = r'[A-Za-z][A-Za-z-]*'
    phrase = rf'{word}(?:\s+{word}){{{len(initialism) - 1}}}'
    patterns = (
        rf'\b({phrase})\s*(?:,\s*)?[\(（]\s*{initialism}\s*[\)）]',
        rf'\b{initialism}\s*[\(（]\s*({phrase})\s*[\)）]',
        rf'[\(（]\s*({phrase})\s*,\s*{initialism}\s*[\)）]',
    )
    result = {}
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            value = ' '.join(match[1].split())
            if ''.join(word[0] for word in value.split()).upper() == initialism:
                result.setdefault(value.casefold(), value)
    return result


def supported_initialism(initialism, evidence):
    values = {}
    for row in evidence:
        for key, text in original_expansions(row['text'], initialism).items():
            record = values.setdefault(key, {'expansion': text, 'sources': []})
            record['sources'].append(row)
    if len(values) != 1:
        return None, 'conflicting_definitions' if values else 'missing_definition'
    return next(iter(values.values())), 'verified_definition'
