"""Optional pinned downloads for the full local-model demonstration."""
import json
from pathlib import Path

from research.local_runtime import download, install
from research.local_range_download import install as install_secondary


def setup(root):
    install(root)
    secondary = json.loads((root / 'research/large_study/secondary_model.json').read_text('utf-8'))
    install_secondary(secondary, root / 'data/local_runtime/secondary')
    embedding = json.loads((root / 'research/completion/local_embedding_spec.json').read_text('utf-8'))
    download(f"https://huggingface.co/{embedding['repository']}/resolve/{embedding['revision']}/{embedding['filename']}",
             root / 'data/local_runtime/embedding' / embedding['filename'], embedding['sha256'], embedding['bytes'])
    print('Pinned local model files verified. Run scripts/start_course_demo.ps1.')


if __name__ == '__main__':
    setup(Path(__file__).resolve().parents[1])
