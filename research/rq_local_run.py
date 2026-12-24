"""Official RQ tree control flow with actual quantized trained-weight inference."""

import argparse
import ast
import json
import math
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np

from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


class NativeSession:
    def __init__(self, folder, *, max_requests=2000, output_cap=100, transport=None):
        self.folder, self.max_requests, self.transport = Path(folder), max_requests, transport
        self.output_cap = output_cap
        self.folder.mkdir(parents=True, exist_ok=True)
        caps = {'requests': max_requests, 'input_tokens': max_requests * 4096, 'output_tokens': max_requests * output_cap}
        if (self.folder / 'caps.json').exists() and read(self.folder / 'caps.json') != caps:
            raise ValueError('RQ local caps changed')
        write_json(self.folder / 'caps.json', caps)

    def invoke(self, tokens, max_tokens=100, *, temperature=0):
        if not 1 <= max_tokens <= self.output_cap:
            raise ValueError('RQ generation output exceeds frozen output cap')
        if len(tokens) + max_tokens > 4096:
            raise ValueError('RQ trained context exceeded; no silent truncation')
        body = {'prompt': tokens, 'n_predict': max_tokens, 'temperature': temperature, 'seed': 20261106,
                'stream': False, 'return_tokens': True, 'n_probs': 1, 'post_sampling_probs': False,
                'cache_prompt': False, 'stop': ['[EOS]'], 'repeat_penalty': 1.0,
                'top_p': .9, 'top_k': 50, 'min_p': 0.0}
        key = content_hash(body)
        path = self.folder / 'requests' / (key + '.json')
        if path.exists():
            prior = read(path)
            if prior.get('request_json') != body or prior.get('state') != 'success':
                raise RuntimeError('RQ input differs or failed/unknown component retained')
            component = self.folder / 'components' / (key + '.json')
            if not component.exists() or read(component)['receipt_sha256'] != sha256(path):
                raise ValueError('RQ raw receipt hash differs')
            return prior['response_json']
        if len(list((self.folder / 'requests').glob('*.json'))) >= self.max_requests:
            raise RuntimeError('RQ persistent local attempt cap reached')
        record = {'id': key, 'endpoint': 'http://127.0.0.1:8776/completion', 'request_json': body,
                  'state': 'reserved', 'paid_api': False, 'started_at': now(),
                  'input_tokens_reserved': len(tokens), 'output_tokens_reserved': max_tokens}
        write_json(path, record)
        began = time.perf_counter()
        try:
            with httpx.Client(timeout=240, trust_env=False, transport=self.transport, follow_redirects=False) as client:
                response = client.post(record['endpoint'], json=body)
            record.update(status_code=response.status_code, response_json=response.json())
            response.raise_for_status()
            value = record['response_json']
            if value.get('truncated') or not isinstance(value.get('tokens'), list):
                raise ValueError('RQ backend returned truncated context or no token IDs')
            record.update(state='success', completed_at=now(), elapsed_s=time.perf_counter() - began)
            write_json(path, record)
            write_json(self.folder / 'components' / (key + '.json'), {'receipt_sha256': sha256(path), 'request_sha256': key})
            return value
        except Exception as error:
            record.update(state='failed', error=type(error).__name__ + ': ' + str(error), completed_at=now())
            write_json(path, record)
            raise


def load_tree():
    source = ROOT / 'research/sources/RQ-RAG-df5f259/retrieval_lm/inference.py'
    expected = read(ROOT / 'research/independent_baselines/source-audit.json')['sources']['rq_rag']['files']['retrieval_lm/inference.py']
    if sha256(source) != expected:
        raise ValueError('Official RQ tree source changed')
    tree = ast.parse(source.read_text('utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {'format_evidences', 'generate_tree_of_thoughts'}]
    if len(tree.body) != 2:
        raise ValueError('Official RQ functions missing')
    namespace = {'re': re}
    exec(compile(tree, str(source), 'exec'), namespace)
    return namespace['generate_tree_of_thoughts']


def answer_confidence(generated, probabilities, eos_id=32007):
    """Hotpot upstream selector averages max probabilities across answer tokens.

    Its first-token-only branch is for multiple-choice tasks, not HotpotQA.
    Greedy decoding supplies these unmodified distributions during generation.
    """
    start = 0
    while start < len(generated) and generated[start] in {32000, 29871, 13}:
        start += 1
    end = generated.index(eos_id) if eos_id in generated else len(generated)
    values = []
    for index in range(start, end):
        if index >= len(probabilities):
            return None
        top = probabilities[index].get('top_logprobs', [])
        if not top or not isinstance(top[0].get('logprob'), (int, float)):
            return None
        values.append(math.exp(top[0]['logprob']))
    return sum(values) / len(values) if values else None


def verify_tokenizer(tokenizer, client):
    """Preserve checkpoint HF legacy=False tokenization by sending integer IDs.

    GGUF's unused text encoder uses legacy whitespace around added tokens.
    Require identical ordinary tokens and every control ID; record that limited
    whitespace difference instead of changing the author's tokenizer settings.
    """
    probes = ['An example query', '[S_Rewritten_Query] An example query [EOS] [A_Response]']
    probes += ['[A_Response]', '[S_Rewritten_Query]', '[S_Decomposed_Query]', '[S_Disambiguated_Query]',
               '[R_Evidences]', '[/R_Evidences]', '[S_Response]', '[EOS]', '<pad>']
    rows = []
    for probe in probes:
        response = client.post('http://127.0.0.1:8776/tokenize', json={'content': probe, 'add_special': False, 'parse_special': True})
        response.raise_for_status()
        native = response.json()['tokens']
        hf = tokenizer.encode(probe, add_special_tokens=False)
        def nonspace(tokens):
            return [token for token in tokens if str(tokenizer.convert_ids_to_tokens(token)).strip('▁')]
        if native != hf and (probe != probes[1] or nonspace(native) != nonspace(hf)):
            raise ValueError('HF/GGUF vocabulary or non-whitespace token IDs differ')
        rows.append({'text': probe, 'hf_input_ids': hf, 'gguf_text_encoder_ids': native, 'equal': native == hf})
    return {'probes': rows, 'input_encoding': 'Unchanged checkpoint HF legacy=False; integer token IDs sent directly',
            'gguf_text_encoder_used_for_inference': False}


class GGUFInferenceBackend:
    """HF generate interface over a real llama.cpp server, never synthetic outputs."""

    device = 'cpu'

    def __init__(self, tokenizer, session, output_cap=100):
        self.tokenizer, self.session = tokenizer, session
        self.generation_config = SimpleNamespace(max_new_tokens=output_cap, do_sample=True, temperature=.6)
        self.final_confidence = {}

    def generate(self, input_ids, **_kwargs):
        import torch
        tokens = input_ids[0].tolist()
        sample = _kwargs.get('do_sample', self.generation_config.do_sample)
        temperature = float(_kwargs.get('temperature', self.generation_config.temperature)) if sample else 0
        value = self.session.invoke(tokens, self.generation_config.max_new_tokens, temperature=temperature)
        generated = list(value['tokens'])
        # Server explicitly excludes its matched stop word from content/tokens.
        # Restore only the recorded matched stop, not a missing model completion.
        stop = value.get('stopping_word')
        if stop == '[EOS]':
            eos = self.tokenizer.convert_tokens_to_ids('[EOS]')
            if not generated or generated[-1] != eos:
                generated.append(eos)
        complete = torch.tensor([tokens + generated], dtype=input_ids.dtype)
        text = self.tokenizer.batch_decode(complete, skip_special_tokens=False)[0].replace('<s> ', '<s>')
        if tokens and tokens[-1] == self.tokenizer.convert_tokens_to_ids('[A_Response]'):
            rows = value.get('completion_probabilities', value.get('probs', []))
            self.final_confidence[text] = answer_confidence(generated, rows)
        return SimpleNamespace(sequences=complete)


def execute(question_count=2, output_cap=256):
    import torch
    from transformers import AutoTokenizer
    from research.local_reproduction_client import LocalReproductionClient

    pointer = read(ROOT / 'research/completion/preflight_pointer.json')
    parent = ROOT / pointer['folder']
    model = ROOT / 'data/local_runtime/rq-original/rq-rag-Q4_K_M.gguf'
    if not model.exists():
        raise ValueError('Actual converted RQ weights are not ready')
    spec = {'parent_sha256': sha256(parent / 'protocol.json'), 'model_sha256': sha256(model),
            'tokenizer': read(ROOT / 'research/completion/rq_tokenizer_provenance.json'),
            'depth': 2, 'expand_on_tokens': ['[S_Rewritten_Query]', '[S_Decomposed_Query]', '[S_Disambiguated_Query]', '[A_Response]'],
            'single_answer_selection': 'maximum mean per-answer-token max probability, official HotpotQA non-multiple-choice rule',
            'confidence_distribution': 'pre-sampling model probabilities from greedy generation, not separate HF teacher-forced pass',
            'tokenizer_input': 'Unchanged checkpoint HF legacy=False; token IDs supplied directly, GGUF text encoder unused',
            'upstream_oracle_flag_for_tree_return_only': True, 'concatenated_oracle_answer_scored': False,
            'question_count': question_count, 'source_sha256': sha256(Path(__file__)),
            'output_cap': output_cap,
            'retrieval': 'shared200 local BGE-M3, top3, max256 RQ tokenizer tokens per passage',
            'query_sampling': {'do_sample': True, 'temperature': 1.0, 'top_p': .9, 'top_k': 50, 'min_p': 0.0, 'seed': 20261106},
            'final_answer_sampling': 'greedy, as explicit upstream do_sample=False',
            'runtime_deviation': 'llama.cpp Q4_K_M actual trained checkpoint, HF token IDs supplied directly'}
    ident = content_hash(spec)[:24]
    folder = ROOT / 'data/reproduction_local' / ('rq-' + ident)
    if not (folder / 'protocol.json').exists():
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
    archived_source = folder / 'source_original.py'
    if not archived_source.exists():
        archived_source.write_bytes(Path(__file__).read_bytes())
    if sha256(archived_source) != spec['source_sha256']:
        raise ValueError('RQ archived runner does not match frozen source')
    session = NativeSession(folder / 'inference', output_cap=output_cap)
    # SentencePiece on Windows cannot consistently open non-ASCII absolute paths.
    # Resolve the same frozen files through an ASCII relative path, without copying them.
    os.chdir(ROOT)
    tokenizer = AutoTokenizer.from_pretrained('data/local_runtime/rq-original', local_files_only=True, padding_side='left')
    backend = GGUFInferenceBackend(tokenizer, session, output_cap=output_cap)
    # Preserve exact upstream special-token IDs through tokenizer and GGUF conversion.
    with httpx.Client(timeout=15, trust_env=False) as client:
        tokenizer_audit = verify_tokenizer(tokenizer, client)
    write_json(folder / 'tokenizer_audit.json', tokenizer_audit)
    dense = parent / 'dense/vectors.sqlite'
    import sqlite3
    with sqlite3.connect(dense.as_uri() + '?mode=ro', uri=True) as db:
        rows = db.execute('SELECT id,document_id,content,vector FROM chunks ORDER BY id').fetchall()
    matrix = np.asarray([np.frombuffer(row[3], dtype=np.float32) for row in rows])
    lookup = {row['document_id']: row for row in read(parent / 'documents.json')}
    retrieval_client = LocalReproductionClient(folder / 'embedding', caps={'requests': 300, 'input_tokens': 2_000_000, 'output_tokens': 0})

    def search(query, corpus=None, index=None):
        vector = retrieval_client.embed_sync([query])[0]
        scores = matrix @ vector / np.linalg.norm(matrix, axis=1)
        order = sorted(range(len(rows)), key=lambda i: (-float(scores[i]), rows[i][0]))[:3]
        evidence = [{'title': lookup[rows[i][1]]['title'],
                     'text': tokenizer.decode(tokenizer.encode(rows[i][2], add_special_tokens=False)[:256], skip_special_tokens=False)} for i in order]
        return evidence, [rows[i][0] for i in order]

    tree = load_tree()
    results = []
    for question in read(parent / 'questions.json')[:question_count]:
        path = folder / 'results' / (question['id'] + '.json')
        if path.exists():
            results.append(read(path))
            continue
        prompt = ('<s><|system|>\nGiven a question that requires multi-hop reasoning, you need to decompose the question and answer based on '
                  'the given context. Please provide a short and concise response.</s>\n<|user|>\n' + question['question'] + '</s>\n<|assistant|>\n')
        args = SimpleNamespace(expand_on_tokens=spec['expand_on_tokens'], task='hotpotqa', search_engine_type='openai_embed', oracle=True)
        _, paths = tree(backend, tokenizer, [prompt], [{'contexts': []}], {}, 2, 3, search, 3, args, 0, [])
        candidates = paths[0]
        for row in candidates:
            row['confidence'] = backend.final_confidence.get(row['prompt'])
        selectable = [row for row in candidates if isinstance(row['confidence'], (float, int))]
        if len(selectable) != len(candidates):
            raise ValueError('Missing actual answer-token probabilities; selection not fabricated')
        chosen = max(selectable, key=lambda row: row['confidence'])
        result = {'question_id': question['id'], 'question': question['question'], 'paths': candidates,
                  'selected_answer': chosen['final_answer'], 'selected_retrieved_chunks': chosen['retrieved_index'],
                  'selection_accessed_gold': False, 'official_tree_function_unchanged': True, 'recorded_at': now()}
        write_json(path, result)
        results.append(result)
        print(json.dumps({'rq_question': len(results), 'planned': question_count, 'paths': len(candidates)}, ensure_ascii=False), flush=True)
    paths_all = [path for result in results for path in result['paths']]
    malformed = sum(path['final_answer'] == 'dummy results, unable to detect valid answer' for path in paths_all)
    selected_valid = sum(result['selected_answer'] != 'dummy results, unable to detect valid answer' for result in results)
    report = {'id': ident, 'state': 'complete', 'questions': len(results), 'real_trained_weights': True,
              'runtime_deviation': spec['runtime_deviation'], 'native_model_requests': len(list((folder / 'inference/requests').glob('*.json'))),
              'embedding_requests': retrieval_client.stats()['requests'], 'paid_api_requests': 0,
              'answer_paths': len(paths_all), 'malformed_paths': malformed, 'selected_valid_answers': selected_valid,
              'path_format_rate': 1 - malformed / len(paths_all), 'output_cap': output_cap,
              'format_preflight_passed': 1 - malformed / len(paths_all) >= .95 and selected_valid == len(results),
              'four_control_branches': True, 'full_paper_reproduction': False, 'checked_at': now(), 'torch_version': torch.__version__}
    write_json(folder / 'summary.json', report)
    write_json(ROOT / 'research/completion/rq_local_status.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', type=int, default=2)
    parser.add_argument('--output-cap', type=int, choices=(100, 256), default=256)
    args = parser.parse_args()
    if not 1 <= args.questions <= 5:
        parser.error('Development probe is1 to5 questions')
    print(json.dumps(execute(args.questions, args.output_cap), ensure_ascii=False))


if __name__ == '__main__':
    main()
