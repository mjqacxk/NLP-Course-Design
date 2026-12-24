import json

import networkx as nx
import pytest

from research import local_runtime_profile as profile


def test_profile_replay_compares_graph_meaning_and_keeps_description_changes_visible(tmp_path):
    a, b = nx.Graph(), nx.Graph()
    a.add_node('A', description='[FIXTURE] original', source_id='c1<SEP>c2', created_at=1)
    b.add_node('A', description='[FIXTURE] original', source_id='c2<SEP>c1', created_at=2)
    pa, pb = tmp_path / 'a.graphml', tmp_path / 'b.graphml'
    nx.write_graphml(a, pa)
    nx.write_graphml(b, pb)
    assert profile.graph_semantics(pa) == profile.graph_semantics(pb)
    b.nodes['A']['description'] = '[FIXTURE] changed meaning'
    nx.write_graphml(b, pb)
    assert profile.graph_semantics(pa) != profile.graph_semantics(pb)


def test_profile_capture_refuses_a_running_controller_before_copying_anything(tmp_path, monkeypatch):
    path = tmp_path / 'research/completion/local_scheduler.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'state': 'running'}), encoding='utf-8')
    monkeypatch.setattr(profile, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='verified controller component boundary'):
        profile.capture()
    assert not (tmp_path / 'data').exists()
