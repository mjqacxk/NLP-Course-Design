"""Original RQ tree and trained weights against a full frozen dense corpus."""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np

from research.local_reproduction_client import LocalReproductionClient
from research.public_benchmark import sha256
from research.paper_protocol import content_hash
from research.reproduction_io import now, write_json
from research.rq_local_run import GGUFInferenceBackend, NativeSession, load_tree, verify_tokenizer

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


class PublicRQ:
    """No question-specific candidate pool, support labels or oracle selection."""

    def __init__(self, folder, database, *, corpus_version, database_sha256):
        from transformers import AutoTokenizer
        self.folder = Path(folder)
        database = Path(database)
        if sha256(database) != database_sha256:
            raise ValueError('Frozen full-corpus vectors changed')
        manifest = read(database.parent / 'manifest.json')
        if manifest['corpus_version'] != corpus_version or manifest['embedding_model'] != 'bge-m3-fp16-local' or manifest['dimension'] != 1024:
            raise ValueError('RQ and other full-corpus baselines use different vectors')
        model_spec = read(ROOT / 'research/completion/rq_runtime_model.json')
        model = ROOT / model_spec['file']
        if sha256(model) != model_spec['sha256']:
            raise ValueError('Actual trained RQ weights changed')
        with httpx.Client(timeout=15, trust_env=False) as client:
            props = client.get('http://127.0.0.1:8776/props')
            props.raise_for_status()
            value = props.json()
            if value['model_alias'] != 'rq-rag-q4km' or Path(value['model_path']).resolve() != model.resolve():
                raise ValueError('The trained RQ checkpoint is not serving on its dedicated endpoint')
            # The author checkpoint specifies legacy=False. Integer token inputs
            # keep its encoding unchanged across llama.cpp's text-tokenizer rules.
            os.chdir(ROOT)
            self.tokenizer = AutoTokenizer.from_pretrained('data/local_runtime/rq-original', local_files_only=True, padding_side='left')
            tokenizer_audit = verify_tokenizer(self.tokenizer, client)
        write_json(self.folder / 'tokenizer_audit.json', tokenizer_audit)
        self.session = NativeSession(self.folder / 'native', max_requests=20000, output_cap=256)
        self.backend = GGUFInferenceBackend(self.tokenizer, self.session, output_cap=256)
        self.embedding = LocalReproductionClient(self.folder / 'embedding', caps={'requests': 10000, 'input_tokens': 60_000_000, 'output_tokens': 0})
        with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as db:
            if db.execute("SELECT count(*) FROM documents WHERE status!='ready'").fetchone()[0]:
                raise ValueError('Full-corpus embedding build is incomplete')
            self.rows = db.execute('SELECT id,document_id,content,vector,start_token,end_token FROM chunks ORDER BY id').fetchall()
        if not self.rows:
            raise ValueError('Empty full-corpus RQ search space')
        self.matrix = np.asarray([np.frombuffer(row[3], dtype=np.float32) for row in self.rows])
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        if self.matrix.shape[1] != 1024 or not np.isfinite(self.matrix).all() or np.any(norms <= 0):
            raise ValueError('Invalid frozen RQ corpus vectors')
        self.matrix /= norms
        self.corpus_version = corpus_version
        self.trace = []
        self.tree = load_tree()
        write_json(self.folder / 'runtimes' / (content_hash(corpus_version)[:24] + '.json'), {'model': model_spec, 'corpus_version': corpus_version,
                   'database_sha256': database_sha256, 'source_chunks': len(self.rows),
                   'query_sampling': {'temperature': 1., 'top_p': .9, 'top_k': 50, 'min_p': 0., 'seed': 20261106},
                   'answer_sampling': 'greedy', 'output_cap': 256, 'context': 4096, 'depth': 2,
                   'selector': 'mean per-answer-token max probability, non-oracle', 'checked_at': now(), 'paid_api_requests': 0})

    def search(self, query, corpus=None, index=None):
        vector = self.embedding.embed_sync([query])[0]
        scores = self.matrix @ vector
        order = sorted(range(len(self.rows)), key=lambda i: (-float(scores[i]), self.rows[i][0]))[:3]
        passages = [{'title': self.rows[i][1], 'text': self.tokenizer.decode(
                         self.tokenizer.encode(self.rows[i][2], add_special_tokens=False)[:256], skip_special_tokens=False)} for i in order]
        ids = [self.rows[i][0] for i in order]
        self.trace.append({'query': query, 'source_chunk_ids': ids, 'retrieved_original_passages': passages,
                           'scores': [float(scores[i]) for i in order], 'corpus_version': self.corpus_version})
        return passages, ids

    def answer(self, question, question_id):
        path = self.folder / 'results' / (question_id + '.json')
        if path.exists():
            value = read(path)
            if value['question'] != question:
                raise ValueError('Frozen RQ question text differs')
            return value
        self.trace = []
        prompt = ('<s><|system|>\nGiven a question that requires multi-hop reasoning, you need to decompose the question and answer based on '
                  'the given context. Please provide a short and concise response.</s>\n<|user|>\n' + question + '</s>\n<|assistant|>\n')
        args = SimpleNamespace(expand_on_tokens=['[S_Rewritten_Query]', '[S_Decomposed_Query]', '[S_Disambiguated_Query]', '[A_Response]'],
                               task='hotpotqa', search_engine_type='openai_embed', oracle=True)
        # The upstream oracle flag only makes its function return all paths.
        # Discard that concatenated answer. Gold data never enters this function.
        _, paths = self.tree(self.backend, self.tokenizer, [prompt], [{'contexts': []}], {}, 2, 3, self.search, 3, args, 0, [])
        candidates = paths[0]
        for row in candidates:
            row['confidence'] = self.backend.final_confidence.get(row['prompt'])
        if not candidates or any(not isinstance(row['confidence'], (int, float)) for row in candidates):
            raise ValueError('Missing actual RQ answer probabilities')
        chosen = max(candidates, key=lambda row: row['confidence'])
        ids = list(dict.fromkeys(chosen['retrieved_index']))
        by_id = {row[0]: row for row in self.rows}
        value = {'question_id': question_id, 'question': question, 'corpus_version': self.corpus_version,
                 'answer': chosen['final_answer'], 'format_failed': chosen['final_answer'] == 'dummy results, unable to detect valid answer',
                 'paths': candidates, 'retrieval_trace': self.trace, 'selected_chunk_ids': ids,
                 'selected_original_chunks': [{'chunk_id': key, 'document_id': by_id[key][1], 'text': by_id[key][2],
                                                'token_start': by_id[key][4], 'token_end': by_id[key][5]} for key in ids],
                 'gold_accessed': False, 'original_tree_unchanged': True, 'raw_probability_selection': True,
                 'paid_api_requests': 0, 'completed_at': now()}
        write_json(path, value)
        return value
