"""Content-addressed research inputs and separate per-run LightRAG storage."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.parsing import digest
from backend.quality import fingerprint
from backend.text_baseline import TextBaseline


def load_snapshot(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    core = {key: value for key, value in manifest.items() if key != "id"}
    if manifest["id"] != fingerprint(core)[:24]:
        raise ValueError("研究快照清单哈希不一致")
    for name, checksum in manifest["files"].items():
        target = (folder / name).resolve()
        if not target.is_relative_to(folder.resolve()) or not target.is_file() or digest(target) != checksum:
            raise ValueError("研究快照文件校验失败：" + name)
    return manifest


def create_snapshot(settings, store, baseline=None):
    baseline = baseline or TextBaseline.build(settings, store, allow_build=False)
    index_id = settings.index_id
    index = settings.data_dir / "indexes" / index_id / index_id
    sources = baseline.rows
    required = ("graph_chunk_entity_relation.graphml", "vdb_chunks.json")
    if any(not (index / name).is_file() for name in required):
        raise ValueError("研究快照需要已持久化的真实图谱与文本向量")
    inputs = {"index/" + index_id + "/" + file.name: file
              for file in index.iterdir() if file.is_file() and file.suffix in {".json", ".graphml"}}
    for name in ("manifest.json", *baseline.manifest["files"]):
        inputs["text/" + name] = baseline.folder / name
    source_content = json.dumps(sources, ensure_ascii=False, sort_keys=True).encode("utf-8")
    files = {name: digest(path) for name, path in sorted(inputs.items())}
    files["sources.json"] = hashlib.sha256(source_content).hexdigest()
    core = {
        "schema": "course-research-corpus-v1", "index_id": index_id,
        "index_spec": settings.index_spec,
        "scope": sorted(settings.kg_scope["pages"], key=lambda page: (page["document_id"], page["page"])),
        "chunks": len(sources), "text_index_id": baseline.manifest["id"],
        "corpus_sha256": baseline.manifest["spec"]["corpus_sha256"],
        "scope_sha256": baseline.manifest["spec"]["scope_sha256"],
        "files": files,
    }
    identity = fingerprint(core)[:24]
    directory = settings.data_dir / "research_snapshots"
    destination = directory / identity
    if destination.exists():
        return destination, load_snapshot(destination)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".preparing-", dir=directory) as temporary:
        prepared = Path(temporary) / "snapshot"
        prepared.mkdir()
        for name, source in inputs.items():
            target = prepared / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        (prepared / "sources.json").write_bytes(source_content)
        (prepared / "manifest.json").write_text(json.dumps({**core, "id": identity}, ensure_ascii=False, indent=2), "utf-8")
        load_snapshot(prepared)
        try:
            prepared.rename(destination)
        except OSError:
            if not destination.exists():
                raise
    return destination, load_snapshot(destination)


def matching_snapshot(settings, baseline):
    graph = settings.data_dir / "indexes" / settings.index_id / settings.index_id / "graph_chunk_entity_relation.graphml"
    for manifest_path in sorted((settings.data_dir / "research_snapshots").glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("index_id") == settings.index_id
                and manifest.get("corpus_sha256") == baseline.manifest["spec"]["corpus_sha256"]
                and manifest.get("text_index_id") == baseline.manifest["id"]
                and manifest.get("files", {}).get("index/" + settings.index_id + "/graph_chunk_entity_relation.graphml") == digest(graph)):
            return manifest_path.parent, load_snapshot(manifest_path.parent)
    raise ValueError("独立研究快照待创建，请先运行 research_snapshot.py --create")


def runtime_index(snapshot, output):
    """Queries may update their own caches while sealed inputs stay hash-verifiable."""
    manifest = load_snapshot(snapshot)
    output = Path(output)
    working = output / "working_index"
    if working.resolve().is_relative_to(Path(snapshot).resolve()):
        raise ValueError("实验运行目录必须位于封存快照之外")
    stamp = working / "snapshot.json"
    if not working.exists():
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".working-", dir=output) as temporary:
            prepared = Path(temporary) / "index"
            shutil.copytree(Path(snapshot) / "index", prepared)
            (prepared / "manifest.json").write_text(json.dumps(manifest["index_spec"], ensure_ascii=False, indent=2), "utf-8")
            (prepared / "snapshot.json").write_text(json.dumps({"id": manifest["id"]}), "utf-8")
            prepared.rename(working)
    if not stamp.is_file() or json.loads(stamp.read_text("utf-8"))["id"] != manifest["id"]:
        raise ValueError("实验运行副本绑定了不同快照")
    for name, checksum in manifest["files"].items():
        if name.startswith("index/") and "llm_response_cache" not in name:
            if digest(working / Path(name).relative_to("index")) != checksum:
                raise ValueError("实验运行副本的索引内容已改变")
    return working
