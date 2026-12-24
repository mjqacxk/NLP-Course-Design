"""Publish a complete serving manifest without rebuilding frozen embeddings."""
import json

from backend.config import ROOT
from backend.release_review import release
from backend.serving_manifest import seal


def main():
    pointer = json.loads((ROOT / 'data/course_design/reviewed-active.json').read_text('utf-8'))
    target = (ROOT / pointer['folder']).resolve()
    state = release(ROOT)
    if not state or pointer['release_id'] != state['id']:
        raise ValueError('审核版本与服务版本不一致')
    print(json.dumps(seal(ROOT, target, state), ensure_ascii=False))


if __name__ == '__main__':
    main()
