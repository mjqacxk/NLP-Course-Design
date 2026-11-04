"""Orthogonal question/evidence labels and explicit human research metadata."""

from typing import Literal
from pydantic import BaseModel, Field

PROTOCOL = "course-evaluation-v2"
CONTENT_TYPES = ("definition", "principle", "comparison", "application", "formula", "synthesis")
EVIDENCE_TYPES = ("single", "integration", "multi_hop", "cross_chapter", "diagram", "insufficient")
EXPOSURES = (
    "prompt_tuning",
    "page_selection",
    "mode_testing",
    "alias_design",
    "output_repair",
    "answer_debugging",
)


class Step(BaseModel):
    id: str
    fact: str = ""
    intermediate_conclusion: str = ""
    evidence_indices: list[int] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    removal_breaks_answer: bool = False


class ResearchLabels(BaseModel):
    content_type: Literal["definition", "principle", "comparison", "application", "formula", "synthesis"] = (
        "definition"
    )
    evidence_types: list[
        Literal["single", "integration", "multi_hop", "cross_chapter", "diagram", "insufficient"]
    ] = Field(default_factory=list)
    split: Literal["development", "validation", "held_out", "unassigned"] = "development"
    split_basis: str = ""
    exposures: dict[str, bool | None] = Field(default_factory=dict)
    exposure_notes: str = ""
    text_sufficiency: Literal["pending", "sufficient", "insufficient"] = "pending"
    point_evidence_groups: dict[str, list[list[int]]] = Field(default_factory=dict)
    reasoning_steps: list[Step] = Field(default_factory=list)
    final_conclusion: str = ""
    human_necessity_confirmed: bool = False
    classification_confirmed: bool = False


def validate_labels(labels, evidence, points):
    if labels is None:
        return
    if not labels["classification_confirmed"]:
        raise ValueError("请确认内容类型、证据类型及开发使用记录")
    if not labels["split_basis"].strip():
        raise ValueError("请记录数据划分依据")
    if labels["split"] == "held_out" and any(v is not False for v in labels["exposures"].values()):
        raise ValueError("已暴露或使用情况未知的题目不能确认为独立测试题")
    if set(labels["exposures"]) != set(EXPOSURES):
        raise ValueError("需要完整记录六种开发使用情况，未知可保留空值")
    if labels["text_sufficiency"] == "pending":
        raise ValueError("请核对原图与OCR，标注文本证据是否足够")
    required = {p["id"] for p in points if p.get("evidence_indices", evidence)}
    if any(not labels["point_evidence_groups"].get(key) for key in required):
        raise ValueError("每个有来源的得分点都需确认必要证据分组")
    if not labels["evidence_types"]:
        raise ValueError("请至少选择一种证据类型")
    for key, groups in labels["point_evidence_groups"].items():
        if key not in {p["id"] for p in points} or any(
            not group or any(i < 0 or i >= len(evidence) for i in group) for group in groups
        ):
            raise ValueError("得分点必要证据分组无效")
    if "multi_hop" not in labels["evidence_types"]:
        return
    steps = labels["reasoning_steps"]
    seen = set()
    if len(steps) < 2 or not labels["human_necessity_confirmed"] or not labels["final_conclusion"].strip():
        raise ValueError("严格多跳需至少两步、最终结论及人工必要性确认")
    for i, step in enumerate(steps):
        if (
            not step["fact"].strip()
            or not step["intermediate_conclusion"].strip()
            or not step["removal_breaks_answer"]
            or not step["evidence_indices"]
            or any(n < 0 or n >= len(evidence) for n in step["evidence_indices"])
            or step["id"] in seen
            or any(dep not in seen for dep in step["depends_on"])
            or (i > 0 and not step["depends_on"])
        ):
            raise ValueError("每步需事实、中间结论、有效证据、前步依赖和移除必要性判断")
        seen.add(step["id"])
    ancestors = set()
    dependencies = {s["id"]: s["depends_on"] for s in steps}

    def visit(ident):
        if ident not in ancestors:
            ancestors.add(ident)
            for dep in dependencies[ident]:
                visit(dep)

    visit(steps[-1]["id"])
    if ancestors != seen:
        raise ValueError("所有必要推理步骤须共同通向最后一步结论")
