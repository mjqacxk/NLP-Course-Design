"""Export the generated bank plus explicit agent-review revisions."""

import copy
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.evidence_question_bank import locate, read  # noqa: E402
from research.paper_protocol import content_hash  # noqa: E402
from research.reproduction_io import now, write_json  # noqa: E402

UNSUPPORTED = {
    'agriculture-doc-0a51bee67d4e9edc2266d007-comparison':
        'The evidence does not establish the stated conventional-production comparison.',
    'agriculture-doc-0a51bee67d4e9edc2266d007-multi_evidence':
        'The two quotations do not establish the requested relationship to the organic industry.',
}


def point(item, text, quote):
    for index, chunk in enumerate(item['chunks']):
        span = locate(chunk['content'], quote)
        if span:
            return {'point': text, 'source': f'C{index + 1}', 'chunk_id': chunk['id'],
                    'span': span, 'quote': span['text']}
    raise ValueError('Agent revision quote not found in the original document')


def revise(record, source):
    ident = record['id']
    changed = False
    if ident == 'agriculture-doc-d55db17284da8e78f27a25a5-fact':
        record['reference_answer'] = 'The Buckfast bee.'
        record['evidence'] = [
            point(source, 'Name the Buckfast bee.',
                  'A well-known example of a strain of bees bred for a specific trait is the Buckfast bee.'),
            point(source, 'Connect this strain to mite resistance and Buckfast Abbey.',
                  "These bees are genetically resistant to tracheal mites _(Acarapis woodi)_ and were developed at England's Buckfast Abbey by the famous beekeeper Brother Adam (1898–1996)."),
        ]
        changed = True
    elif ident == 'legal-doc-c85b4a511229224a55ec9b9b-fact':
        record['question'] = 'How is the Aggregate Capital ceiling calculated from Net Receivables Balance and Required Reserves?'
        record['reference_answer'] = 'Aggregate Capital cannot exceed 100% of Net Receivables Balance minus Required Reserves.'
        record['evidence'] = [point(source, 'Subtract Required Reserves before applying the cap.',
            'the Aggregate Capital is no greater than 100% of the amount equal to (i) the Net Receivables Balance, minus (ii) the Required Reserves.')]
        changed = True
    elif ident == 'legal-doc-c85b4a511229224a55ec9b9b-number_or_name':
        record['question'] = 'Which UCC section defines the Agent’s control over Collection Accounts and Lock-Boxes in the agreement?'
        record['reference_answer'] = 'Section 9-104 of the UCC.'
        record['evidence'] = [point(source, 'Identify UCC Section 9-104.',
            'Seller has taken all steps necessary to ensure that the Agent has “control” (within the meaning of Section 9-104 of the UCC of all applicable jurisdictions) over all its Collection Accounts and Lock-Boxes.')]
        changed = True
    elif ident == 'legal-doc-59d901358f3ea5f61021bbe8-number_or_name':
        record['question'] = 'Which numbered section of the agreement is titled No Waivers, Remedies Cumulative?'
        record['reference_answer'] = 'Section 14.7.'
        record['evidence'] = [point(source, 'Identify Section 14.7.',
                                   'Section 14.7. No Waivers, Remedies Cumulative')]
        changed = True
    elif ident == 'agriculture-doc-f132ba63130b7fe55733e244-principle':
        record['evidence'][1] = point(source, 'Button mushrooms do not require equal illumination.',
            "because _Agaricus brunnescens_ , the Button mushroom, is not photosensitive, no provisions are made for the equal illumination of the beds' surfaces.")
        changed = True
    elif ident == 'agriculture-doc-0a51bee67d4e9edc2266d007-principle':
        record['evidence'] = [point(source, 'Compare similar products for efficiency using their lifetime costs.',
            'Life Cycle cost accounting calculates the true cost of material components of products, their use and ultimate disposal or recycling throughout their lifetime. This allows for a comparison between similar products to determine which is the more efficient.')]
        changed = True
    if changed:
        record['flags'] = []
        record['status'] = 'autonomous_silver'
        record['agent_revision'] = 'Question, reference or quote corrected against original source; original generator response retained.'
    return changed


def main():
    pointer = read(ROOT / 'research/evidence_question_bank/pointer.json')
    folder = ROOT / pointer['folder']
    original = read(folder / 'dataset.json')
    base_summary = read(folder / 'summary.json')
    if len(original) != 80 or content_hash(original) != base_summary['dataset_sha256']:
        raise ValueError('Finish and verify all eighty generated slots before export')
    sources = {row['document']['id']: row for row in read(folder / 'sources.json')}
    records = copy.deepcopy(original)
    revisions = []
    for record in records:
        record['initial_status'] = record['status']
        if revise(record, sources[record['document_id']]):
            revisions.append(record['id'])
        if record['id'] in UNSUPPORTED:
            record['flags'].append('agent_review_insufficient_evidence')
            record['agent_review_reason'] = UNSUPPORTED[record['id']]
        if len(record['reference_answer'].split()) > 35:
            record['flags'].append('reference_exceeds_planned_length')
        question = record['question'].casefold()
        if any(text in question for text in ('c1', 'c2', 'two excerpts', 'first excerpt', 'second excerpt')):
            record['flags'].append('question_not_self_contained')
        record['flags'] = sorted(set(record['flags']))
        record['status'] = 'needs_revision' if record['flags'] else 'autonomous_silver'
        for evidence in record['evidence']:
            if evidence['span']:
                text = next(c['content'] for c in sources[record['document_id']]['chunks']
                            if c['id'] == evidence['chunk_id'])
                span = evidence['span']
                if text[span['start']:span['end']] != span['text']:
                    raise ValueError('Exported evidence differs from the original source')
    accepted = [record for record in records if record['status'] == 'autonomous_silver']
    for split in ('development', 'validation'):
        subset = [record for record in accepted if record['split'] == split]
        write_json(folder / (split + '.json'), {'dataset_version': content_hash(records), 'items': subset,
                   'human_gold': False, 'source_split': split, 'method_answers_recorded': 0})
    write_json(folder / 'audited_dataset.json', records)
    summary = {'id': folder.name, 'candidates': len(records), 'status_counts': dict(Counter(r['status'] for r in records)),
               'accepted_coverage': {key: dict(Counter(r[key] for r in accepted)) for key in ('domain', 'type', 'split')},
               'base_dataset_sha256': content_hash(original), 'dataset_version': content_hash(records),
               'agent_revisions': revisions, 'human_gold': False, 'method_answers_recorded': 0, 'updated_at': now()}
    write_json(folder / 'audited_summary.json', summary)
    write_json(ROOT / 'research/evidence_question_bank/audited_summary.json', summary)
    lines = ['# 四域扩展题目清单', '',
             f'80 道候选题。自主初审通过 {len(accepted)} 道，其余保留修订标记。', '',
             '以下列出参考答案草稿、得分点及原文位置。字符位置为选定原文块内的零起始位置，终点不包含。', '']
    for record in records:
        lines += [f"## {record['id']}", '',
                  f"领域 {record['domain']} · 类型 {record['type']} · 分组 {record['split']} · 状态 {record['status']}", '',
                  record['question'], '', '**参考答案草稿**', '', record['reference_answer'], '',
                  '**必要得分点与原文**', '']
        for evidence in record['evidence']:
            lines.append('- ' + evidence['point'])
            if evidence['span']:
                span = evidence['span']
                lines += ['', '> ' + span['text'].replace('\n', ' '), '',
                          f"原文块 {evidence['chunk_id']}，字符 {span['start']}–{span['end']}。", '']
            else:
                lines += ['', '引文尚未定位，待修订。', '']
        lines += [f"[原始文档]({(ROOT / record['document_path']).as_posix()})", '']
        if record['flags']:
            lines += ['修订标记 ' + ', '.join(record['flags']), '']
    (folder / 'question_catalog.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
