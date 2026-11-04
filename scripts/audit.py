"""Reproducible read-only material audit; extracted artifacts are separate."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.store import Store
from backend.parsing import tokenize


def main():
    store = Store(Settings().data_dir)
    records, signatures = [], []
    paths = sorted((ROOT / "课件").rglob("*"), key=lambda p: (
        int(re.search(r"lec(\d+)", p.name, re.I).group(1)) if re.search(r"lec(\d+)", p.name, re.I) else 999,
        p.name))
    for path in paths:
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".pdf", ".pptx"}:
            records.append({"name": path.name, "size": path.stat().st_size, "status": "unsupported"})
            continue
        doc = store.register(path)
        pages = store.parse_document(doc["id"])
        text = "\n".join(p["text"] for p in pages)
        record = {"id": doc["id"], "name": path.name, "path": str(path), "sha256": doc["sha256"],
                  "format": path.suffix, "size": path.stat().st_size, "pages": len(pages),
                  "characters": sum(len(p["text"]) for p in pages), "empty_pages": [p["page"] for p in pages if not p["text"]],
                  "review_pages": [p["page"] for p in pages if p["needs_review"]],
                  "possible_scan_pages": [p["page"] for p in pages if p.get("possible_scan")],
                  "image_pages": sum(p["images"] > 0 for p in pages),
                  "formula_marker_pages": sum(p.get("formula_markers", 0) > 0 for p in pages),
                  "replacement_characters": text.count("�"), "already_registered": doc.get("duplicate", False),
                  "sample_titles": [p["title"] for p in pages[:6]], "status": "parsed"}
        records.append(record)
        signatures.append(set(tokenize(text)))
        print(f"{path.name}: {len(pages)} pages / {record['characters']} chars", flush=True)
    similar = []
    valid = [r for r in records if r["status"] == "parsed"]
    seen_hashes = {}
    for record in valid:
        record["duplicate_of"] = seen_hashes.get(record["sha256"])
        seen_hashes.setdefault(record["sha256"], record["name"])
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            a, b = signatures[i], signatures[j]
            similarity = len(a & b) / max(1, len(a | b))
            if similarity > 0.6:
                similar.append({"a": valid[i]["name"], "b": valid[j]["name"],
                                "token_set_jaccard": round(similarity, 4),
                                "decision": "review_only_not_auto_deduplicated"})
    output = {"files": records, "similar_pairs": similar,
              "method": "SHA256 exact dedup; name/format/page count and lexical-set similarity candidates. Similar chapters remain separate.",
              "limitations": "RapidOCR 1.2.3 local OCR on image pages; confidence is not character accuracy. PDF tables not reconstructed; formula semantics, image meaning and reading order require visual review."}
    (ROOT / "docs/material_inventory.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), "utf-8")
    lines = ["# 课程资料审计", "", "扫描目录：`课件/`。原始文件未修改。完整清单与逐页提取见 `docs/material_inventory.json`、`data/parsed/`。", "",
             "|课件|MiB|页/幻灯片|提取字符|低文本/异常页|含图片页|公式符号页|", "|---|---:|---:|---:|---|---:|---:|"]
    for r in valid:
        lines.append(f"|{r['name']}|{r['size']/1048576:.2f}|{r['pages']}|{r['characters']}|{r['review_pages']}|{r['image_pages']}|{r['formula_marker_pages']}|")
    lines.extend(["", f"合计 {len(records)} 份文件，{sum(r['pages'] for r in valid)} 页，{sum(r['size'] for r in records)/1048576:.2f} MiB。",
                  f"相同哈希的重复文件数：{len(valid) - len({r['sha256'] for r in valid})}。再次运行不会重复入库。",
                  f"疑似相似文档对：{json.dumps(similar, ensure_ascii=False)}", "", "## 提取质量及覆盖", "",
                  "章节覆盖只按实际文件名和提取标题报告，不据此推断完整教学大纲。没有导入 PPTX 副本。",
                  "全部课件的原始文本层为空，已采用本地 RapidOCR 1.2.3 提取中英文文字，按页保存识别框、置信度、来源哈希和原页图像入口。OCR 不等于逐字准确。",
                  "表格重构未运行；保留页面图像和文字坐标供检查。公式识别不等同于 LaTeX 重建，模型图的图形语义尚未提取。未调用视觉语言模型，未生成图像描述。",
                  "乱码统计采用 U+FFFD 替换符，不能发现所有字体编码问题。页面图像在系统中可逐页查看。", "",
                  "视觉抽检详见 `docs/PARSING_QUALITY.md`。课件页脚编号与 PDF 物理页号可能不同，界面与引用使用物理页，元数据保留可识别的页脚编号。", "",
                  "## 每份课件前六页标题", ""])
    for r in valid:
        lines.append(f"- **{r['name']}**：" + " / ".join(r['sample_titles']))
    (ROOT / "docs/COURSE_MATERIAL_INVENTORY.md").write_text("\n".join(lines) + "\n", "utf-8")


if __name__ == "__main__":
    main()
