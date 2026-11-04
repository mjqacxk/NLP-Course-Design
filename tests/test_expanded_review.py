"""Independent expanded-review routes must never switch the paid chat index."""

import json

import networkx as nx
from fastapi.testclient import TestClient

from backend.config import ROOT, Settings
from backend.expansion import expansion_settings
from backend.main import create_app


def test_expanded_graph_review_is_separate_from_original_chat_profile(tmp_path):
    s = Settings(root=ROOT, data_dir=tmp_path)
    expanded = expansion_settings(s)
    path = tmp_path / "indexes" / expanded.index_id / expanded.index_id
    path.mkdir(parents=True)
    graph = nx.Graph()
    graph.add_node("fixture-expanded-entity", description="not real research evidence", entity_type="fixture")
    nx.write_graphml(graph, path / "graph_chunk_entity_relation.graphml")
    with TestClient(create_app(s)) as client:
        original = client.get("/api/quality/graph").json()
        result = client.get("/api/expanded/api/quality/graph").json()
        assert original["index_id"] == s.index_id and not original["items"]
        assert (
            result["index_id"] == expanded.index_id
            and result["items"][0]["name"] == "fixture-expanded-entity"
        )
        assert client.get("/api/health").json()["index_id"] == s.index_id
        visual=client.get('/api/expanded/graph').json()
        assert visual['nodes'][0]['id']=='fixture-expanded-entity'
        assert visual['index_id']==expanded.index_id and visual['total_nodes']==1
        label = client.post(
            "/api/expanded/api/quality/graph/review",
            json={
                "snapshot": result["snapshot"],
                "item_id": "fixture-expanded-entity",
                "label": "uncertain",
                "reviewer": "unit-test-fixture",
            },
        )
        assert label.status_code == 200
        assert not client.get("/api/quality/graph").json()["reviews"]
        history = client.get("/api/expanded/api/quality/export/history").text
        assert json.loads(history)["payload"]["item_id"] == "fixture-expanded-entity"
