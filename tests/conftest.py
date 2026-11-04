import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def no_implicit_embedding_network(monkeypatch):
    # A real key may now exist in .env. Tests must explicitly opt into a transport or a live test.
    monkeypatch.setenv("EMBEDDING_CALLS_ENABLED", "false")
    monkeypatch.setenv("MODEL_CALLS_ENABLED", "false")
    monkeypatch.setenv("KG_EMBEDDING_CALLS_ENABLED", "false")
    for name in ("LLM_API_KEY", "EMBEDDING_API_KEY", "EMBEDDING_BINDING_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def pytest_addoption(parser):
    parser.addoption("--run-live-embedding", action="store_true", default=False)
    parser.addoption("--run-live-deepseek", action="store_true", default=False)
