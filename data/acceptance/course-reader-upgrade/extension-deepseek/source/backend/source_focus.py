"""Locate literal OCR excerpts without treating lexical matches as entailment."""

import hashlib
import math
import re
import unicodedata

from backend.text_baseline import tokens


def text_hash(text):
    return hashlib.sha256(text.strip().encode('utf-8')).hexdigest()


def normalized_positions(text):
    characters, positions = [], []
    for offset, char in enumerate(text):
        for value in unicodedata.normalize('NFKC', char).casefold():
            if not value.isspace():
                characters.append(value)
                positions.append(offset)
    return ''.join(characters), positions


def locate_excerpt(text, quote):
    flattened, positions = normalized_positions(text)
    needle, _ = normalized_positions(quote)
    if len(needle) < 4:
        return None
    start = flattened.find(needle)
    if start < 0 or flattened.find(needle, start + 1) >= 0:
        return None
    return {'start': positions[start], 'end': positions[start + len(needle) - 1] + 1,
            'text': text[positions[start]:positions[start + len(needle) - 1] + 1]}


def excerpt_for_question(text, question):
    """Return an original passage for navigation, with no semantic-support claim."""
    query_terms = {term for term in tokens(question) if len(term) > 1}
    lines = list(re.finditer(r'[^\n]+', text))
    candidates = []
    for index, line in enumerate(lines):
        end = lines[min(index + 1, len(lines) - 1)].end()
        excerpt = text[line.start():end].strip()
        if not 8 <= len(excerpt) <= 360 or re.fullmatch(r'(?i)page\s*\d+', excerpt):
            continue
        overlap = query_terms & set(tokens(excerpt))
        weight = sum(2 if term.isascii() else 1 for term in overlap)
        if weight and locate_excerpt(text, excerpt):
            first_line_overlap = query_terms & set(tokens(line.group()))
            first_line_weight = sum(2 if term.isascii() else 1 for term in first_line_overlap)
            candidates.append((weight, first_line_weight, -line.start(), -len(excerpt), excerpt))
    if candidates:
        return max(candidates)[-1]
    # Translated questions can retrieve English-only pages with no literal overlap.
    # Offer an early page excerpt for navigation, retaining its locator-only label.
    for index, line in enumerate(lines):
        end = lines[min(index + 1, len(lines) - 1)].end()
        excerpt = text[line.start():end].strip()
        if 30 <= len(excerpt) <= 360 and locate_excerpt(text, excerpt):
            return excerpt
    return None


def bind_evidence(source, index_id, question):
    quote = excerpt_for_question(source['text'], question)
    return {**source, 'index_id': index_id, 'ocr_sha256': text_hash(source['text']),
            'excerpt': quote, 'excerpt_kind': 'retrieval_locator' if quote else None}


def focus_regions(text, metadata, quote, page_width, page_height):
    span = locate_excerpt(text, quote)
    if span is None:
        return {'state': 'unmatched_or_ambiguous', 'span': None, 'regions': []}
    flattened, original = normalized_positions(text)
    start = next(i for i, offset in enumerate(original) if offset >= span['start'])
    end = next((i for i, offset in enumerate(original) if offset >= span['end']), len(original))
    scale = metadata.get('ocr_render_scale')
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        return {'state': 'no_ocr_geometry', 'span': span, 'regions': []}
    width, height = math.ceil(page_width * scale), math.ceil(page_height * scale)
    regions, covered, cursor = [], set(), 0
    for box in metadata.get('ocr_boxes', []):
        needle, _ = normalized_positions(box.get('text', ''))
        if not needle:
            continue
        position = flattened.find(needle, cursor)
        if position < 0:
            continue
        cursor = position + len(needle)
        overlap = set(range(max(start, position), min(end, cursor)))
        if not overlap:
            continue
        bbox = box.get('bbox', [])
        if len(bbox) != 4 or any(len(point) != 2 for point in bbox):
            continue
        coordinates = [float(value) for point in bbox for value in point]
        if not all(math.isfinite(value) for value in coordinates):
            continue
        left = max(0, min(point[0] for point in bbox) / width)
        top = max(0, min(point[1] for point in bbox) / height)
        right = min(1, max(point[0] for point in bbox) / width)
        bottom = min(1, max(point[1] for point in bbox) / height)
        if right <= left or bottom <= top:
            continue
        covered.update(overlap)
        regions.append({'x': left, 'y': top, 'width': right - left, 'height': bottom - top})
    state = 'matched' if len(covered) >= 0.8 * (end - start) else 'incomplete_ocr_geometry'
    return {'state': state, 'span': span, 'regions': regions if state == 'matched' else []}
