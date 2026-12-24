"""Create an agent-readable, source-bound review queue without new inference calls."""
import argparse
import json
from pathlib import Path

from backend.atomic_io import write_json
from backend.course_graph_build import (EXTRACT_SYSTEM, bind_relation, extraction_payload, prepare)
from backend.course_graph_publish import predicate_gate
from backend.course_text_index import read_json
from research.paper_protocol import content_hash


def collect(root):
    _, target, _, _, entries, matches, batches, _, _ = prepare(root)
    grouped = {}
    for batch in batches:
        payload, schema, pages = extraction_payload(batch, matches, entries)
        messages = [{'role': 'system', 'content': EXTRACT_SYSTEM},
                    {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
        path = target / 'raw-extraction' / (content_hash([messages, schema]) + '.json')
        if not path.exists():
            continue
        for page, rows in read_json(path)['response'].items():
            for raw in rows:
                row, _ = bind_relation({**raw, 'page': page}, pages, matches, entries)
                if not row:
                    continue
                edge = {'source': row['subject'], 'target': row['object'], 'predicate': row['predicate']}
                if not predicate_gate(edge, row['evidence']['quote'], entries):
                    continue
                ident = content_hash([row['subject'], row['predicate'], row['object']])[:20]
                old = grouped.get(ident)
                if old and len(old['quote']) <= len(row['evidence']['quote']):
                    continue
                source = pages[page]
                grouped[ident] = {'id': ident, **edge,
                    'subject_label': entries[row['subject']]['label'], 'object_label': entries[row['object']]['label'],
                    'name': source['name'], 'page': source['page_start'], 'quote': row['evidence']['quote'],
                    'evidence': [{k: row['evidence'][k] for k in ('page_key', 'start', 'end')}]}
    queue = sorted(grouped.values(), key=lambda r: (int(r['name'].split(' ')[0][3:]), r['page'], r['id']))
    write_json(target / 'agent-review-queue.json', queue)
    return target, queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=20)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target, queue = collect(root)
    print('workspace', target, 'total', len(queue))
    for i, row in enumerate(queue[args.start:args.start + args.count], args.start):
        print(json.dumps({'n': i, **row}, ensure_ascii=False))


if __name__ == '__main__':
    main()
