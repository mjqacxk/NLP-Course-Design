"""Orthogonal question/evidence labels and explicit human research metadata."""

from typing import Literal
from pydantic import BaseModel, Field, StrictInt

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
    point_evidence_groups: dict[str, list[list[StrictInt]]] = Field(default_factory=dict)
    point_evidence_id_groups: dict[str, list[list[str]]] | None = None
    image_support: Literal["supported", "insufficient"] | None = None
    index_support: Literal["sufficient", "insufficient"] | None = None
    reasoning_steps: list[Step] = Field(default_factory=list)
    final_conclusion: str = ""
    human_necessity_confirmed: bool = False
    classification_confirmed: bool = False


def evidence_id(source):
    return f"{source['document_id']}:{source['page']}"


def evidence_groups(labels, evidence):
    """Use stable page IDs for new drafts, positional references for immutable legacy snapshots."""
    ids = [evidence_id(source) for source in evidence]
    if len(ids) != len(set(ids)):
        raise ValueError("同一题的证据页不能重复")
    groups = labels.get("point_evidence_id_groups")
    if groups is None:
        groups = labels.get("point_evidence_groups", {})
        if any(
            type(i) is not int or not 0 <= i < len(ids)
            for sets in groups.values()
            for group in sets
            for i in group
        ):
            raise ValueError("得分点必要证据分组存在无效页码引用")
        groups = {key: [[ids[i] for i in group] for group in sets] for key, sets in groups.items()}
    for sets in groups.values():
        if any(
            not group or len(group) != len(set(group)) or any(i not in ids for i in group) for group in sets
        ) or len({frozenset(g) for g in sets}) != len(sets):
            raise ValueError("得分点必要证据分组包含空组、重复项或已删除来源")
    return groups


def validate_labels(labels, evidence, points, *, require_current=False):
    if labels is None:
        if require_current:
            raise ValueError("请完成研究标签与证据核验")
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
    if (
        require_current
        and evidence
        and (
            labels.get("image_support") is None
            or labels.get("index_support") is None
            or labels.get("point_evidence_id_groups") is None
        )
    ):
        raise ValueError("请分别核对原图、OCR、实际索引及必要证据分组")
    groups = evidence_groups(labels, evidence)
    required = {p["id"] for p in points if p.get("evidence_indices", evidence)}
    if any(not groups.get(key) for key in required):
        raise ValueError("每个有来源的得分点都需确认必要证据分组")
    if not labels["evidence_types"]:
        raise ValueError("请至少选择一种证据类型")
    for key, sets in groups.items():
        if key not in {p["id"] for p in points}:
            raise ValueError("得分点必要证据分组无效")
        point = next(p for p in points if p["id"] == key)
        if "evidence_indices" in point:
            sources = {evidence_id(evidence[i]) for i in point["evidence_indices"] if 0 <= i < len(evidence)}
            if any(set(group) - sources for group in sets):
                raise ValueError("必要证据须属于该得分点的支持来源")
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
