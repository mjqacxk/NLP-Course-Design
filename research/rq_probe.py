"""Run two pinned upstream RQ-RAG functions with explicit offline fixtures only."""

import ast
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'df5f2597eec9c229e1d54a6884bf236236870b32'


def reference_functions(root=ROOT):
    folder = Path(root) / 'research/sources/RQ-RAG-df5f259'
    commit = subprocess.check_output(['git', '-C', str(folder), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != COMMIT:
        raise ValueError('RQ-RAG reference commit changed')
    file = folder / 'retrieval_lm/inference.py'
    source = file.read_text('utf-8')
    definitions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
                   and node.name in {'format_evidences', 'generate_tree_of_thoughts'}]
    if len(definitions) != 2:
        raise ValueError('Expected upstream inference functions not found')
    namespace = {'re': re}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(file), 'exec'), namespace)
    return namespace, {'commit': commit, 'source_sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
                       'loaded_functions': [node.name for node in definitions]}


def probe(root=ROOT):
    namespace, source = reference_functions(root)
    generated, retrieved = [], []

    class Inputs(dict):
        def to(self, device):
            assert device == 'fixture-only'
            return self

    class Tokenizer:
        def __call__(self, text, **kwargs):
            return Inputs(input_text=text)

        def batch_decode(self, sequences, **kwargs):
            return sequences

    class Model:
        device = 'fixture-only'

        def generate(self, input_text, **kwargs):
            generated.append(input_text)
            if input_text.endswith('[A_Response]'):
                return SimpleNamespace(sequences=[input_text + '[FIXTURE] Sequence models are connected.[EOS]'])
            return SimpleNamespace(sequences=[input_text + 'HMM CRF fixture query[EOS]'])

    def search(query, corpus):
        retrieved.append(query)
        assert corpus[0]['id'] == 'fixture-doc'
        return [{'title': '[FIXTURE] Source', 'text': '[FIXTURE] HMM and CRF are sequence models.'}], [0]

    args = SimpleNamespace(expand_on_tokens=['[S_Rewritten_Query]', '[S_Decomposed_Query]', '[S_Disambiguated_Query]', '[A_Response]'],
                           task='hotpotqa', search_engine_type='fixture-local', oracle=True)
    predictions, paths = namespace['generate_tree_of_thoughts'](
        Model(), Tokenizer(), ['[FIXTURE] Question about sequence models.'], [{'contexts': [{'id': 'fixture-doc'}]}],
        {}, 1, 1, search, 3, args, None, None)
    assert len(retrieved) == 3 and len(generated) == 7
    assert len(paths) == 1 and len(paths[0]) == 4
    assert all(path['done'] and path['final_answer'].startswith('[FIXTURE]') for path in paths[0])
    assert [path['retrieved_index'] for path in paths[0]].count([0]) == 3
    assert predictions[0].count('[FIXTURE]') == 4
    return {'fixture_only': True, 'source': source, 'original_query_routes_tested': ['rewrite', 'decompose', 'disambiguate'],
            'model_fixture_calls': len(generated), 'local_fixture_retrieval_calls': len(retrieved), 'final_paths': len(paths[0]),
            'tested_max_depth': 1, 'checkpoint_loaded': False, 'model_api_requests': 0,
            'important_deviations': ['AST loads only two exact upstream functions, not the torch/transformers command-line environment.',
                                     'Upstream oracle=True concatenates all four candidate answers; no ground truth supplied. This output is not an accepted single-answer paper comparison configuration.',
                                     'Trained checkpoint inference, context limits and path-selection policy remain unverified.'],
            'checked_at': datetime.now(timezone.utc).isoformat(), 'probe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    report = probe()
    target = ROOT / 'research/independent_baselines/rq-probe.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
