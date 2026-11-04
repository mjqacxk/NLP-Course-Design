"""Record observations made after opening the three source page images."""
import json
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "research/parsing_spotcheck.json"
data = json.loads(path.read_text("utf-8"))
observations = {
    "位移性": "PDF 23 页与原图 Page 23 一致。位移性、Displacement 及主体定义可读；人物介绍中的少量识别差异仍保留原图核查。",
    "Viterbi": "PDF 75 页与原图 Page 75 一致。算法标题和主体叙述可检索；delta、下标与条件概率公式 OCR 明显不完整，不能作为可靠公式文本。原图保留。",
    "CBOW": "实际 PDF 第 30 页印刷标签为 Page 40。CBOW / Skip-gram 两种模型名称可检索；图中箭头语义未重建，必须查看原图。所有跳转采用 PDF 物理页号。"}
for check in data["checks"]:
    check["verification"] = "agent_visual_checked"
    check["observations"] = observations[check["query"]]
    check["reviewer_kind"] = "Codex agent visual inspection"
    check["human_gold_label"] = False
data["scope"] = "Three agent visual spot-checks of source identity, headings and body text. Not an OCR accuracy benchmark or human gold standard."
path.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
