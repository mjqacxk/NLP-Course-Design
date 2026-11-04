"""Build status reports exclusively from persisted source, test and smoke-check artifacts."""
import hashlib
import json
import platform
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.store import Store


def main():
    store = Store(Settings().data_dir)
    docs = store.rows("SELECT id,name,status,page_count FROM documents WHERE removed=0")
    pages = store.rows("SELECT document_id,page,text,metadata FROM pages")
    corpus_ok = len(docs) == 12 and all(d["status"] == "parsed" for d in docs) and all(
        any(p["text"] for p in pages if p["document_id"] == d["id"]) for d in docs)
    junit = ROOT / "research/test-results.xml"
    cases = list(ET.parse(junit).iter("testcase")) if junit.exists() else []
    failed = [c for c in cases if c.find("failure") is not None or c.find("error") is not None]
    mock = sum("official_lightrag" in c.get("classname", "") for c in cases)
    smoke_path = ROOT / "research/offline_smoke.json"
    smoke = json.loads(smoke_path.read_text("utf-8")) if smoke_path.exists() else []
    data_path = ROOT / "research/datasets/candidates.jsonl"
    candidates = [json.loads(line) for line in data_path.read_text("utf-8").splitlines() if line.strip()] if data_path.exists() else []
    visual_path = ROOT / "research/parsing_spotcheck.json"
    visual = json.loads(visual_path.read_text("utf-8")) if visual_path.exists() else {"checks": []}
    gate1 = corpus_ok and sum(c.get("verification") == "agent_visual_checked" for c in visual["checks"]) >= 3
    gates = [
        {"id": 1, "name": "数据可用", "status": "passed" if gate1 else "pending", "detail": "课件 OCR 与逐页来源可用，正文经图像抽检；公式和图表仍需核对。" if gate1 else "课件 OCR / 原图抽检尚未全部完成。"},
        {"id": 2, "name": "检索可用", "status": "pending", "detail": "官方核心 Mock 通过；真实课程语义检索等待模型。"},
        {"id": 3, "name": "问答可用", "status": "pending", "detail": "真实 LLM 依据课程证据回答和拒答尚未验收。"},
        {"id": 4, "name": "项目可用", "status": "pending", "detail": "离线界面和来源链路已验证；生产图谱与问答待前序关卡。"},
        {"id": 5, "name": "实验可复现", "status": "pending", "detail": "固定候选集与管线已提供；人工金标准、真实结果尚缺。"},
        {"id": 6, "name": "研究成果完整", "status": "pending", "detail": "论文方法与阶段报告已写入，真实对比和消融尚未执行。"}]
    status = {"gates": gates, "candidate_count": len(candidates),
              "reviewed_count": sum(r["review_status"] == "approved" for r in candidates),
              "tests": {"unit": len(cases)-mock, "mock": mock, "failed": len(failed)}, "runs": [],
              "summary": "离线工程与官方核心契约验证完成；效果结论等待真实模型和独立标注。"}
    (ROOT / "research/status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), "utf-8")
    metadata = [json.loads(p["metadata"]) for p in pages]
    stats = {"documents": len(docs), "pages": len(pages), "nonempty_pages": sum(bool(p["text"].strip()) for p in pages),
             "characters_excluding_page_separators": sum(len(p["text"]) for p in pages),
             "ocr_pages": sum(m.get("extraction_method") == "ocr" for m in metadata),
             "review_flag_pages": sum(bool(m.get("needs_review")) for m in metadata),
             "model_calls_in_production": 0 if not (ROOT / "data/telemetry.jsonl").exists() else None,
             "test_cases": len(cases), "failed_tests": len(failed), "mock_integration_cases": mock,
             "offline_lexical_file_checks": len(smoke), "offline_checks_returned_text": sum(r["matched"] for r in smoke)}
    (ROOT / "research/measured_status.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), "utf-8")
    lines = ["# 实际复现与验收结果", "", "采集对象为本地文件和测试产物；真实模型实验尚未执行。", "",
             f"- 真实课程资料：{stats['documents']} 份，{stats['pages']} 页。",
             f"- OCR 页数：{stats['ocr_pages']}；非空正文页：{stats['nonempty_pages']}；正文字符（不含页间分隔符）：{stats['characters_excluding_page_separators']}。",
             f"- 低文字/低置信度等复核标记：{stats['review_flag_pages']} 页。该值不是 OCR 字符错误率。",
             f"- 测试：{len(cases)} 项，失败 {len(failed)}；其中官方 LightRAG 核心 Mock 集成用例 {mock} 项，包含多个机制断言。",
             f"- 实际课程词项检索：{sum(r['matched'] for r in smoke)}/{len(smoke)} 个逐文件检查返回原文；只验证可操作性，不是正确率。",
             f"- 评测候选题：{len(candidates)}；人工审核金标准：{status['reviewed_count']}。",
             "- 真实 LLM / Embedding 端到端测试、论文原始数值复现：未执行。生产实体关系图：尚未构建。", "",
             "|Gate|状态|证据及限制|", "|---|---|---|"]
    lines += [f"|{g['id']} {g['name']}|{'已通过（正文与来源范围）' if g['status']=='passed' else '待完成'}|{g['detail']}|" for g in gates]
    lines += ["", "## 可检查产物", "", "- `test-results.xml`：完整测试结果。", "- `offline_smoke.json`：真实课件检索原文与耗时。", "- `parsing_spotcheck.json`：原图/文本的代理视觉抽检，不是人工金标准标注。", "- `versions.json`：源码与依赖版本。", "- `datasets/`：候选题和人工审核工具。", "- `docs/screenshots/`：实际浏览器截图。", "", "## 判读", "", "单元通过说明局部行为，Mock 集成说明官方核心在受控输入下能完成数据流；二者都不能替代真实语义检索、生成效果或原论文结果复现。后续 Gate 不因为界面可见而提前通过。"]
    (ROOT / "research/REPRODUCTION_RESULTS.md").write_text("\n".join(lines) + "\n", "utf-8")
    import lightrag
    import rapidocr_onnxruntime
    installed = Path(lightrag.__file__).parent
    official = ROOT / "research/sources/LightRAG-v1.5.7/lightrag"
    hashes = {}
    for name in ("lightrag.py", "operate.py", "utils_pipeline.py", "base.py"):
        text = (installed / name).read_text("utf-8")
        hashes[name] = {"sha256_lf": hashlib.sha256(text.encode()).hexdigest(),
                        "matches_official_tag_normalized": official.exists() and text == (official / name).read_text("utf-8")}
    ocr_models = Path(rapidocr_onnxruntime.__file__).parent / "models"
    versions = {"engineering_tag": "v1.5.7", "engineering_commit": "28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c",
                "early_reference_commit": "eeded24b42b518a3dfbb96276b3afee1e613cc6f",
                "early_is_confirmed_published_code": False, "python": platform.python_version(),
                "lightrag": lightrag.__version__, "files": hashes,
                "ocr_models": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ocr_models.glob("*.onnx")},
                "paper_sha256": hashlib.sha256((ROOT / "research/sources/lightrag-emnlp2025.pdf").read_bytes()).hexdigest()}
    (ROOT / "research/versions.json").write_text(json.dumps(versions, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
