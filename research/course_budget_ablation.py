"""Replay both frozen prompts with twice the output allowance on the same course questions."""
import hashlib
from pathlib import Path
from research.paired_course_comparison import evaluate, payload_hash, request_payload, save
from research.verify_comparison_confirmation import audit, read

ORIGINAL = Path(__file__).parent / 'course_comparison_confirmation'
OUT = Path(__file__).with_suffix('')
LIMIT = 640

def run():
    audit(ORIGINAL)
    OUT.mkdir(exist_ok=True)
    data = (ORIGINAL / 'inputs.json').read_bytes()
    frozen = OUT / 'inputs.json'
    if not frozen.exists():
        frozen.write_bytes(data)
    if frozen.read_bytes() != data:
        raise ValueError('Frozen cases differ from the 320-token condition')
    print('Inputs SHA256:', hashlib.sha256(data).hexdigest(), flush=True)
    evaluate(OUT, frozen, 1349, max_tokens=LIMIT)

def summarize():
    results = {}
    details = []
    for arm in ('baseline', 'aligned'):
        rows = []
        for folder, limit in ((ORIGINAL, 320), (OUT, LIMIT)):
            audit(folder, limit)
            key = read(folder / 'key.json')
            ratings = {r['id']:r for r in read(folder / 'review.json')['rows']}
            answers = {}
            for case in read(folder / 'inputs.json'):
                ident = case['id']
                label = next(k for k in 'AB' if key[ident + k] == arm)
                digest = payload_hash(request_payload(case, arm, limit))
                raw = read(folder / (digest + '.json'))
                choice = raw['choices'][0]
                answers[ident] = dict(runtime=(raw['system_fingerprint'], raw['model'], raw['usage']['prompt_tokens']),
                                      text=choice['message']['content'], stop=choice['finish_reason'],
                                      tokens=raw['usage']['completion_tokens'], scores=ratings[ident][label])
            rows.append(answers)
        previous, current = rows
        assert previous.keys() == current.keys()
        assert all(v["runtime"] == current[k]["runtime"] for k,v in previous.items())
        changes = [sum(current[k]['scores']) - sum(v['scores']) for k,v in previous.items()]
        extensions = [k for k,v in previous.items() if v['stop']=='length'
                      and current[k]['text']!=v['text'] and current[k]['text'].startswith(v['text'].rstrip())]
        for k,v in previous.items():
            details.append(dict(id=k, arm=arm, previous_stop=v['stop'], current_stop=current[k]['stop'],
                                previous_scores=v['scores'], current_scores=current[k]['scores'],
                                identical=v['text']==current[k]['text'], prefix_extension=k in extensions))
        results[arm] = dict(improved=sum(d>0 for d in changes), tied=changes.count(0),
                            declined=sum(d<0 for d in changes), prefix_extensions=len(extensions),
                            identical=sum(current[k]['text']==v['text'] for k,v in previous.items()),
                            budgets=[dict(limit=limit, total_tokens=sum(v['tokens'] for v in values.values()),
                                          length_stops=sum(v['stop']=='length' for v in values.values()),
                                          completeness=sum(v['scores'][0] for v in values.values()),
                                          support=sum(v['scores'][1] for v in values.values()))
                                     for limit,values in zip((320,LIMIT),rows)])
    summary = dict(questions=len(previous), arms=results, paired=audit(OUT,LIMIT)['outcomes'], details=details)
    save(OUT / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--summarize', action='store_true')
    if parser.parse_args().summarize:
        print(summarize()['arms'])
    else:
        run()
