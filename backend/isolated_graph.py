"""Derive a process-unique LightRAG storage namespace from its directory."""
import hashlib
from pathlib import Path

from research.local_graph_runtime import make_rag


def isolated_rag(directory, label, client):
    directory = Path(directory).resolve()
    suffix = hashlib.sha256(str(directory).encode('utf-8')).hexdigest()[:16]
    return make_rag(directory, label + '_' + suffix, client)
