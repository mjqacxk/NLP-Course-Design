"""Hash every immutable input of the live graph, separately from research records."""
import json
from pathlib import Path

from backend.atomic_io import write_json
from backend.parsing import digest
from research.paper_protocol import content_hash

GRAPH_FILES = ('graph_chunk_entity_relation.graphml', 'vdb_chunks.json', 'vdb_entities.json',
               'vdb_relationships.json', 'kv_store_text_chunks.json', 'kv_store_entity_chunks.json',
               'kv_store_relation_chunks.json', 'kv_store_full_docs.json', 'kv_store_full_entities.json',
               'kv_store_full_relations.json', 'kv_store_doc_status.json')


def required_files():
    return ['ready.json', 'sources.json', 'lexical.sqlite', *['graph/course_demo/' + n for n in GRAPH_FILES]]


def seal(root, target, state):
    root, target = Path(root).resolve(), Path(target).resolve()
    if not target.is_relative_to(root / 'data/course_design/reviewed'):
        raise ValueError('审定图谱路径无效')
    existing = sorted(target.glob('serving-manifest-*.json'))
    if existing:
        if len(existing) != 1:
            raise ValueError('同一审定版本出现多个清单，请使用新的发布版本。')
        pointer = {'folder': target.relative_to(root).as_posix(), 'release_id': state['id'],
                   'manifest': existing[0].name, 'manifest_sha256': digest(existing[0])}
        data = verify(target, pointer)
        if data['documents'] != {r['document_id']: r['source_sha256'] for r in state['ocr_pages']}:
            raise ValueError('审定清单的文档版本与发布审核不一致')
        write_json(root / 'data/course_design/reviewed-active.json', pointer)
        return pointer
    value = {'schema': 1, 'release_id': state['id'],
             'documents': {r['document_id']: r['source_sha256'] for r in state['ocr_pages']},
             'files': {name: digest(target / name) for name in required_files()}}
    name = 'serving-manifest-' + content_hash(value)[:24] + '.json'
    path = target / name
    if not path.exists():
        write_json(path, value)
    pointer = {'folder': target.relative_to(root).as_posix(), 'release_id': state['id'],
               'manifest': name, 'manifest_sha256': digest(path)}
    write_json(root / 'data/course_design/reviewed-active.json', pointer)
    return pointer


def verify(target, pointer):
    name = pointer.get('manifest', '')
    if Path(name).name != name or not name.startswith('serving-manifest-') or not name.endswith('.json'):
        raise ValueError('审定图谱尚无完整发布清单，请运行 seal_serving_index。')
    path = target / name
    if digest(path) != pointer.get('manifest_sha256'):
        raise ValueError('审定索引清单已变化')
    data = json.loads(path.read_text('utf-8'))
    if name != 'serving-manifest-' + content_hash(data)[:24] + '.json':
        raise ValueError('审定索引清单身份已变化')
    if data.get('schema') != 1 or data.get('release_id') != pointer['release_id'] or set(data['files']) != set(required_files()):
        raise ValueError('审定索引清单不完整或版本不一致')
    for filename, fingerprint in data['files'].items():
        if digest(target / filename) != fingerprint:
            raise ValueError('审定索引文件已变化：' + filename)
    return data
