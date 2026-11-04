import json
import re

import tiktoken


def make_chunks(doc_id, pages, settings):
    """Fixed-token baseline or page/paragraph-aware chunks, with reversible provenance."""
    encoder = tiktoken.get_encoding("cl100k_base")
    chunks = []
    size, overlap = settings.chunk_tokens, settings.overlap
    rules = json.loads((settings.root / "config/terms.json").read_text("utf-8"))["rules"]

    def append(text, start, end, title):
        if not text.strip():
            return
        header = f"[SOURCE document={doc_id} pages={start}-{end} section={title}]\n"
        aliases = []
        if settings.normalize:
            for rule in rules:
                if any(re.search(re.escape(a), text, re.I) for a in [rule["canonical"], *rule["aliases"]]):
                    aliases.append(rule["canonical"] + " / " + " / ".join(rule["aliases"]))
        extra = "\n[术语索引别名，非课件原文] " + "; ".join(aliases) if aliases else ""
        chunks.append({"text": header + text + extra, "page_start": start,
                       "page_end": end, "title": title, "document_id": doc_id})

    if settings.strategy == "fixed":
        all_tokens, boundaries = [], []
        for page in pages:
            tokens = encoder.encode(page["text"] + "\n", disallowed_special=())
            boundaries.append((len(all_tokens), len(all_tokens) + len(tokens), page))
            all_tokens.extend(tokens)
        for start in range(0, len(all_tokens), size - overlap):
            end = min(start + size, len(all_tokens))
            covered = [p for a, b, p in boundaries if a < end and b > start]
            append(encoder.decode(all_tokens[start:end]), covered[0]["page"], covered[-1]["page"],
                   covered[0]["title"])
            if end == len(all_tokens):
                break
    else:
        for page in pages:
            # Paragraphs remain intact when possible; long paragraphs split at token budget.
            paragraphs = re.split(r"\n\s*\n", page["text"])
            buffer = []
            for paragraph in paragraphs:
                tokens = encoder.encode(paragraph + "\n\n", disallowed_special=())
                if buffer and len(buffer) + len(tokens) > size:
                    append(encoder.decode(buffer), page["page"], page["page"], page["title"])
                    buffer = buffer[-overlap:] if overlap else []
                if len(tokens) > size:
                    if buffer:
                        append(encoder.decode(buffer), page["page"], page["page"], page["title"])
                        buffer = []
                    for start in range(0, len(tokens), size - overlap):
                        append(encoder.decode(tokens[start:start + size]), page["page"], page["page"], page["title"])
                        if start + size >= len(tokens):
                            break
                else:
                    buffer.extend(tokens)
            if buffer:
                append(encoder.decode(buffer), page["page"], page["page"], page["title"])
    return chunks

