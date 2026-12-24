"""Create or verify an isolated 40-page research corpus without model requests."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import Settings
from backend.expansion import expansion_settings
from backend.store import Store
from backend.text_baseline import TextBaseline
from research.corpus_snapshot import create_snapshot, matching_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="Create a content-addressed copy of the existing research index")
    args = parser.parse_args()
    settings = expansion_settings(Settings())
    store = Store(settings.data_dir)
    baseline = TextBaseline.build(settings, store, allow_build=False)
    folder, manifest = create_snapshot(settings, store, baseline) if args.create else matching_snapshot(settings, baseline)
    print(json.dumps({"id": manifest["id"], "index_id": manifest["index_id"], "pages": len(manifest["scope"]),
                      "chunks": manifest["chunks"], "path": str(folder), "files_verified": len(manifest["files"]),
                      "model_requests": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
