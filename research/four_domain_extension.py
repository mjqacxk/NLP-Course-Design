"""Add new paired questions to the official LightRAG four-domain local reproduction."""
import argparse
import asyncio
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import shutil

import tiktoken

from research import four_domain_mini as mini
from research.local_reproduction_client import STRING, object_schema
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256, write_json
from research.reproduction_io import now
from research.stage5_experiments import run_lock

OUT = Path(__file__).resolve().with_suffix('')
PARENT = ROOT/mini.read(ROOT/'research/four_domain_mini/results.json')['folder']
WORK = ROOT/'data/reproduction_local/four_domain_extension'/PARENT.name
QUESTION_PROMPT = mini.QUESTION_SYSTEM + ' Ask about different information from the previously asked questions.'


def freeze():
    spec = mini.read(PARENT/'protocol.json')['spec']
    assert version('lightrag-hku') == spec['official_version']
    assert all(sha256(ROOT/f)==digest for f,digest in spec['code_sha256'].items())
    files = {p.relative_to(PARENT).as_posix():sha256(p) for d in mini.DOMAINS for p in (PARENT/d/'graph').rglob('*') if p.is_file()}
    protocol = dict(parent=PARENT.name,version=spec['official_version'],index_files=files,
                    previous_questions=sha256(PARENT/'questions.json'),sources=sha256(PARENT/'sources.json'),
                    question_prompt=QUESTION_PROMPT,code_sha256=sha256(Path(__file__)),
                    sample='four questions per domain, same learner/practitioner explain/compare roles; tokens 600:1000 of each existing source chunk',
                    conditions='same official naive/hybrid retrieval, answer prompt, evidence cap, reader and AB/BA judge as parent; no index expansion',
                    primary='Overall preference after order exchange; retain order disagreement, tie, and unscored',
                    comparison_order='new cohort separately; pooled totals descriptive')
    path=OUT/'protocol.json'
    if path.exists():
        assert mini.read(path)==protocol
    else:
        write_json(path,protocol)
    return protocol


async def new_questions(client):
    archive = WORK/'questions.json'
    if archive.exists():
        saved = mini.read(archive)
        assert content_hash(saved['domains']) == saved['sha256']
        return saved['domains']
    old = mini.read(PARENT/'questions.json')['domains']
    source = mini.read(PARENT/'sources.json')
    encoder = tiktoken.get_encoding('cl100k_base')
    result = {}
    for domain in mini.DOMAINS:
        texts=[encoder.decode(encoder.encode(row['content'],disallowed_special=())[600:1000])
               for doc in source[domain] for row in doc['chunks']]
        previous = [q['question'] for q in old[domain]]
        payload = dict(domain=domain, slots=mini.SLOTS, excerpts=texts, previously_asked=previous)
        generated = await mini.chat(client,QUESTION_PROMPT,payload,object_schema(dict.fromkeys(mini.SLOTS,STRING)),mini.OUTPUT_CAPS['questions'])
        fresh = [generated[slot].strip() for slot in mini.SLOTS]
        assert all(0<len(q)<=600 for q in fresh) and len({q.casefold() for q in fresh+previous})==8
        result[domain] = [dict(id='extension_'+slot,question=q) for slot,q in zip(mini.SLOTS,fresh)]
    write_json(archive,dict(domains=result,sha256=content_hash(result),frozen_at=now()))
    return result


def summarize(questions):
    domains = mini.summarize(WORK,questions)
    old = mini.read(ROOT/'research/four_domain_mini/results.json')['domains']
    def aggregate(records):
        return dict(sum((Counter(r['preferences']['Overall']) for r in records.values()),Counter()))
    prior, current = aggregate(old), aggregate(domains)
    result = dict(old_n=sum(r['questions'] for r in old.values()),new_n=sum(len(v) for v in questions.values()),
                  domains=domains,prior=prior,new=current,pooled=dict(Counter(prior)+Counter(current)),
                  question_sha256=content_hash(questions),work=WORK.relative_to(ROOT).as_posix())
    write_json(OUT/'summary.json',result)
    print(result['new'],flush=True)


async def run():
    protocol = freeze()
    WORK.mkdir(parents=True,exist_ok=True)
    with run_lock(WORK):
        client = mini.MiniSession(WORK/'inference',caps=mini.CAPS)
        questions = await new_questions(client)
        for domain in mini.DOMAINS:
            marker=WORK/domain/'index.json'
            if not marker.exists():
                shutil.copytree(PARENT/domain/'graph',WORK/domain/'graph',dirs_exist_ok=True)
                assert all(sha256(WORK/path)==h for path,h in protocol['index_files'].items() if path.startswith(domain+'/'))
                write_json(marker,mini.read(PARENT/domain/'index.json'))
            await mini.compare(WORK,domain,questions[domain],client)
        summarize(questions)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    if parser.parse_args().verify:
        freeze()
        bank=mini.read(WORK/'questions.json')
        assert content_hash(bank['domains'])==bank['sha256']
        summarize(bank['domains'])
    else:
        asyncio.run(run())
