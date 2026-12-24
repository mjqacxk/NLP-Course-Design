"""One source-validity rule for retrieval, repaired answers and final publication."""
from pathlib import Path

from backend.parsing import digest


def valid_sources(store, sources, *, expected=None, strict=False):
    output, documents = [], {}
    for source in sources:
        ident = source['document_id']
        fingerprint = expected.get(ident) if expected is not None else source.get('document_sha256')
        if expected is not None and source.get('document_sha256') not in (None, fingerprint):
            fingerprint = None
        if ident not in documents:
            try:
                doc = store.document(ident)
                documents[ident] = doc if (not doc['removed'] and doc['status'] == 'parsed'
                    and digest(Path(doc['path'])) == doc['sha256']) else None
            except (KeyError, OSError, TypeError):
                documents[ident] = None
        doc = documents[ident]
        if not doc or not fingerprint or doc['sha256'] != fingerprint:
            if strict:
                raise ValueError('回答期间课件已归档或变更，请重新检索。')
            continue
        output.append({**source, 'document_sha256': fingerprint})
    return output


ANSWER_METADATA = ('citations', 'scope', 'mode', 'method', 'index_id', 'timings', 'model', 'policy',
                   'answer_cache_hit', 'citation_validation', 'release_policy', 'citation_repair_usage',
                   'usage_total', 'context', 'part_diagnostics', 'answer_policy', 'verification',
                   'grounding', 'quality_usage_before', 'quality_usage_after', 'elapsed_s', 'provider', 'paid_api_requests')


def answer_metadata(result):
    return {key: result[key] for key in ANSWER_METADATA if key in result}


def published_sources(store, result, *, expected=None):
    """Revalidate everything exposed in a response, including debug retrieval text."""
    result['citations'] = valid_sources(store, result.get('citations', []), expected=expected, strict=True)
    result['evidence'] = valid_sources(store, result.get('evidence', []), expected=expected, strict=True)
    if 'raw_retrieval' in result:
        raw = result['raw_retrieval']
        allowed = {r['chunk_id'] for r in result['evidence']}
        result['raw_retrieval'] = {'status': raw.get('status'), 'source_filtered': True,
            'data': {'chunks': [r for r in raw.get('data', {}).get('chunks', []) if r.get('chunk_id') in allowed]}}
    return result
