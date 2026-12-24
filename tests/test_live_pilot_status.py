import json

from backend.live_pilot_status import inventory, ledger
from backend.main import create_app
from backend.budget import TokenBudget
from fastapi.testclient import TestClient
from tests.test_rectification import corpus


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def test_live_status_is_read_only_and_keeps_development_out_of_gold(tmp_path):
    settings, *_ = corpus(tmp_path)
    ident = 'b' * 24
    folder = settings.root / 'data/research_live_pilots' / ident
    plan = {'id': ident, 'planned_answers': 1, 'spec': {'questions': [{'id': 'q', 'question': 'Fixture?', 'category': 'definition'}],
            'methods': ['bge'], 'caps': {'usd': 0.4}}}
    write(settings.root / 'research/live_pilot/plan.json', plan)
    write(folder / 'plan.json', plan)
    with TestClient(create_app(settings)) as client:
        response = client.get('/api/research/live-pilot').json()
        assert response['state'] == 'awaiting_budget' and response['human_gold'] is False
        assert response['llm_usage']['requests'] == 0
        assert not (folder / 'model_state').exists()
        assert client.get('/api/research/live-pilot?question_id=untracked').status_code == 400
        write(folder / 'results/q-bge.json', {'question_id': 'q', 'method': 'bge', 'answer': {'answer': '[FIXTURE]'}})
        result = client.get('/api/research/live-pilot?question_id=q').json()
        assert result['state'] == 'complete' and result['results'][0]['answer']['answer'] == '[FIXTURE]'
        assert 'authorization' not in result
    assert inventory(settings.root)['completed_answers'] == 1


def test_live_ledger_counts_uncertain_requests_conservatively_without_writing(tmp_path):
    path = tmp_path / 'budget.sqlite'
    budget = TokenBudget(path, 'pilot', {'requests': 2, 'input_tokens': 200, 'output_tokens': 20, 'cost': 0.02})
    token = budget.reserve(100, 10, 0.01)
    before = path.read_bytes()
    assert ledger(path, 'pilot')['unknown_usage_requests'] == 1
    assert ledger(path, 'pilot')['cost_charged_to_cap'] == 0.01
    assert path.read_bytes() == before
    budget.finish(token, {'input_tokens': 30, 'output_tokens': 4, 'estimated_cost': 0.001})
    assert ledger(path, 'pilot')['cost_charged_to_cap'] == 0.001
