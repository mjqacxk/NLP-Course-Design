"""Prepare evidence-grounded review drafts and rubrics; never approves or calls a model."""

import collections
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import Settings
from backend.expansion import expansion_settings
from backend.quality import fingerprint, folded, validate_qa
from backend.store import Store, now

# Point evidence lists are zero-based indexes into each question's frozen source list.
SPECS = {
    "nlp-013": (
        "definition",
        "NLP研究目标",
        [("实现人与计算机之间的自然语言交流", [0]), ("探索实现该目标的理论与方法", [0])],
    ),
    "nlp-003": ("definition", "NLP缩写", [("Natural Language Processing", [0])]),
    "nlp-025": (
        "definition",
        "HMM要素",
        [
            ("A：隐藏状态转移概率矩阵", [0, 1]),
            ("B：隐藏状态到观察状态的发射概率矩阵", [0, 2]),
            ("π：初始隐藏状态概率分布", [2]),
        ],
    ),
    "nlp-043": ("definition", "Word2Vec架构名称", [("CBOW", [0]), ("Skip-gram", [0])]),
    "nlp-027": (
        "definition",
        "HMM任务与算法",
        [("Evaluation：前向和后向算法", [0]), ("Learning：Baum-Welch", [0]), ("Decoding：Viterbi", [0])],
    ),
    "nlp-056": ("definition", "Transformer组成", [("Self-attention", [0]), ("全连接网络", [0])]),
    "nlp-049": (
        "principle",
        "RNN历史状态",
        [("上一时刻隐藏状态参与当前计算", [0]), ("历史信息通过递归隐藏状态传递", [0])],
    ),
    "nlp-053": ("principle", "遗忘门", [("门值0阻断相应信息", [0]), ("门值1让相应信息通过", [0])]),
    "nlp-057": (
        "principle",
        "注意力与位置",
        [("Self-Attention本身没有显式位置信息", [0]), ("课件用正弦/余弦位置函数补充位置", [0])],
    ),
    "nlp-046": (
        "principle",
        "负采样",
        [
            ("避免词表维度Softmax的指数加和开销", [0]),
            ("以正例相对负例的对比关系训练词向量", [0]),
            ("课件使用sigmoid而非完整Softmax归一化", [0]),
        ],
    ),
    "nlp-040": ("principle", "平滑", [("为零概率分配非零概率质量", [0]), ("相应下调原有非零概率", [0])]),
    "nlp-006": (
        "comparison",
        "NLU与NLG",
        [
            ("NLU理解自然语言的意义", [0]),
            ("NLG用文本表达给定意图/思想", [0]),
        ],
    ),
    "nlp-048": (
        "comparison",
        "CBOW与Skip-gram方向",
        [("CBOW：上下文词输入，预测中心词", [0]), ("Skip-gram：中心词输入，预测上下文词", [0])],
    ),
    "nlp-060": (
        "comparison",
        "BERT与GPT-1",
        [
            ("BERT为Encoder-only/Transformer编码器", [0, 1]),
            ("BERT任务为MLM与上下句检测", [0]),
            ("GPT-1为Decoder-only", [1]),
            ("GPT-1预训练目标为下一词预测", [1]),
        ],
    ),
    "nlp-054": (
        "comparison",
        "状态与门控",
        [("RNN隐藏状态传递历史信息", [0]), ("LSTM遗忘门控制信息保留/通过", [1])],
    ),
    "nlp-058": (
        "principle",
        "缩放点积注意力流程",
        [("Q/K进行MatMul并Scale", [0]), ("可选Mask后执行SoftMax", [0]), ("权重与V做MatMul得到输出", [0])],
    ),
    "nlp-059": (
        "principle",
        "多头投影",
        [
            ("原图用1/2标识两个head的独立投影", [0]),
            ("得到各自的b^{i,1}与b^{i,2}", [0]),
            ("拼接后经W^O得到b^i", [0]),
        ],
    ),
    "nlp-034": (
        "definition",
        "CRF观测与标签",
        [
            ("X为给定观测序列", [0, 1]),
            ("Y为给定X条件下的标签/输出序列", [0, 1]),
            ("图中相邻Y按一维链相连", [1]),
        ],
    ),
    "nlp-074": (
        "cross_chapter",
        "语言模型与词表示",
        [
            ("语言模型计算序列概率/按上文预测下一词", [0]),
            ("Word2Vec通过窗口上下文学习词表示", [1, 2]),
            ("比较二者直接训练目标的不同", [0, 1, 2]),
        ],
    ),
    "nlp-077": (
        "cross_chapter",
        "RNN与Transformer",
        [
            ("RNN隐藏状态携带历史信息", [1]),
            ("循环计算必须沿时间步顺序进行", [0]),
            ("课件指出顺序计算限制训练并行且长依赖路径长", [0]),
        ],
    ),
    "nlp-080": (
        "cross_chapter",
        "HMM与CRF图结构",
        [("HMM展示有向隐藏状态转移及发射", [0]), ("CRF章节改用无向边", [1]), ("CRF章节引入全局归一化", [1])],
    ),
    "nlp-086": (
        "multi_hop",
        "序列建模动机链",
        [
            ("长历史需求与RNN隐藏状态相联系", [0, 1]),
            ("用遗忘门0/1含义解释信息保留", [2]),
            ("联系循环按步计算限制与Transformer的自注意力动机", [3]),
        ],
    ),
    "nlp-087": (
        "multi_hop",
        "打分与位置信息",
        [
            ("打分图由Q/K内容相关性给出关联权重", [0]),
            ("联系缺少位置信息这一限制", [1]),
            ("解释位置函数补充顺序信号", [0, 1]),
        ],
    ),
    "nlp-091": (
        "multi_hop",
        "因果建模与下一词预测",
        [
            ("语言模型以历史为条件预测后续词", [1]),
            ("GPT当前位置只依赖过去的信息", [0]),
            ("由二者联系说明不应利用未来词信息", [0, 1]),
        ],
    ),
    "nlp-097": (
        "unanswerable",
        "未知准确率",
        [("说明没有人工准确率测量，不能提供提升百分比", []), ("不把功能通过/图谱规模当成准确率", [])],
    ),
    "nlp-094": (
        "unanswerable",
        "缺失数值解码条件",
        [("指出未给定观测序列和完整模型参数", []), ("明确无法给出唯一数值路径，不编造结果", [])],
    ),
}

RECOMMENDED = [
    "nlp-013",
    "nlp-025",
    "nlp-027",
    "nlp-034",
    "nlp-049",
    "nlp-053",
    "nlp-057",
    "nlp-040",
    "nlp-046",
    "nlp-006",
    "nlp-048",
    "nlp-060",
    "nlp-074",
    "nlp-077",
    "nlp-080",
    "nlp-086",
    "nlp-087",
    "nlp-091",
]
TYPE_MAP = {
    "definition": "fact",
    "principle": "concept",
    "comparison": "comparison",
    "cross_chapter": "cross_chapter",
    "multi_hop": "multi_hop",
    "unanswerable": "unanswerable",
}


CONTENT_CHECKS = {
    "nlp-013": "课件目标定义有直接文字；不扩展到未列出的任务清单。",
    "nlp-003": "缩写题过于简单，保留备选；只按英文全称计分，避免重复给缩写分。",
    "nlp-025": "A/B/π符号分散于54/56/57页；OCR将π识为元，须核对原图。",
    "nlp-043": "与048共享来源；本题仅考架构名称，048考输入输出方向，优先后者。",
    "nlp-027": "三项算法映射均有直接文字；Baum_Welch/大小写差异不应扣分。",
    "nlp-056": "已补全Transformer课件名和PDF物理页码；属于课件简写，不代表完整组件清单。",
    "nlp-049": "答案按递归传递历史信息评分；不把课件的所有过去词表述扩展为无损记忆保证。",
    "nlp-053": "评分对象为遗忘门各分量的0/1极限含义，不要求实际sigmoid输出恰好等于0或1。",
    "nlp-057": "只要求指出缺少位置与sin/cos；不按有OCR错位的下标公式计分。",
    "nlp-046": "38物理页的页脚为48；依据课件的正负例比较与sigmoid表述评分。",
    "nlp-040": "定性解释平滑，不要求缺少计数输入的数值计算或指定平滑算法。",
    "nlp-006": "NLU与NLG各一个必要得分点，避免再为重复的目标差异表述计分。",
    "nlp-048": "输入输出方向来自原图箭头，OCR未完整表达箭头；人审原图后决定是否保留在文本RAG实验。",
    "nlp-060": "限定GPT-1，区分预训练目标与任务微调；不泛化为所有BERT/GPT版本。",
    "nlp-054": "与049/053知识点重叠，放入备选；隐藏状态与门功能不是同一层级的组件比较。",
    "nlp-058": "图中Mask为可选；只考流程，不要求缺少Q/K/V数值的矩阵计算。",
    "nlp-059": "多头下标依赖原图；已把输出合并方式补入题干，使三个得分点都有所问。",
    "nlp-034": "线性链判据改为相邻Y的一维链连接；不以X/Y长度或结构相同作为充分条件。",
    "nlp-074": "Word2Vec同样使用预测训练，差异在直接任务/产物；不能说Word2Vec完全不做词预测。",
    "nlp-077": "按章节联系历史状态与顺序计算限制；不推断未经测量的训练加速数值。",
    "nlp-080": "86页破解思路针对MEMM的局部归一化；不推导HMM也具有同一标注偏置问题。",
    "nlp-086": "已明确RNN/LSTM与Transformer两份课件；三段必要联系分别评分，性能优劣不单独计知识分。",
    "nlp-087": "要求结合打分页与位置页；Q/K点积可从OCR读出，符号和连线仍需核对原图。",
    "nlp-091": "需解释历史条件与不可利用未来词的联系；不要求OCR缺损的损失公式复写。",
    "nlp-097": "考察课件之外的本项目实验结果；只验证当前证据内无法给出数值，正式实验后需重新审核。",
    "nlp-094": "未给观测序列与完整参数是有意设置的拒答条件；无唯一数值解码路径。",
}


def main():
    s = Settings()
    store = Store(s.data_dir)
    root = s.root / "research/stage6"
    root.mkdir(exist_ok=True)
    original = json.loads((s.root / "research/stage5/datasets.json").read_text("utf-8"))["current40"]
    scope = {(p["document_id"], p["page"]) for p in expansion_settings(s).kg_scope["pages"]}
    rows = []
    for old in original:
        row = json.loads(json.dumps(old, ensure_ascii=False))
        category, topic, points = SPECS[row["id"]]
        row.update(
            category=category,
            topic=topic,
            original_question_type=old["question_type"],
            question_type=TYPE_MAP[category],
            review_status="pending",
            reviewer="",
            reviewed_at="",
            reviewer_kind=None,
            recommended=row["id"] in RECOMMENDED,
            recommendation_rank=RECOMMENDED.index(row["id"]) + 1 if row["id"] in RECOMMENDED else None,
            recommendation_reason="主题/类别覆盖、条件明确、来源在当前40页"
            if row["id"] in RECOMMENDED
            else "拒答单独评测"
            if category == "unanswerable"
            else "备选：与推荐题知识点重叠或更依赖图中符号",
            scoring_points=[
                {"id": f"p{i + 1}", "text": text, "weight": 1, "evidence_indices": indices}
                for i, (text, indices) in enumerate(points)
            ],
            review_notes="",
            draft_origin="agent-prepared; only explicit human approval creates gold",
        )
        # Keep methodological cautions in review notes, not in the concise reference answer.
        answer = row["reference_answer"]
        for stop in [
            "公式下标与符号需",
            "图中具体门控路径需",
            "精确维度和下标需",
            "具体乘积和分段目标",
            "此区别依赖原图箭头",
            "运算箭头和先后顺序需",
            "公式照录原图符号",
            "条件概率的归一化公式需",
            "；不能据这几页",
            "它是跨页解释",
            "；不能将 OCR",
        ]:
            answer = answer.split(stop)[0].rstrip("。；， ") + "。"
        if row["id"] == "nlp-049":
            answer = "上一时刻隐藏状态参与当前时刻计算，历史序列信息通过递归隐藏状态传递。"
        if row["id"] == "nlp-034":
            row["question"] = "根据课件文字与链结构图，线性链CRF中的X、Y分别表示什么？图中相邻标签如何连接？"
            answer = "X表示给定的观测序列，Y表示给定X条件下的标签/输出序列；图中相邻位置的Y按一维链结构相连。"
        if row["id"] == "nlp-056":
            row["question"] = "Transformer课件PDF物理第18页如何概括Transformer的组成？"
        if row["id"] == "nlp-059":
            row["question"] = "根据Transformer多头示意图，两个head的投影符号如何区分，各head输出如何合并？"
        if row["id"] == "nlp-086":
            row["question"] = (
                "结合RNN与LSTM和Transformer两份课件，解释长历史需求、RNN隐藏状态、LSTM遗忘门与循环计算限制之间的联系。"
            )
            answer = "RNN通过隐藏状态传递较长历史信息；LSTM遗忘门通过门值控制信息保留；Transformer章节进一步指出循环按时间步计算限制并行，长依赖路径较长，因此转向自注意力建模。"
        if row["id"] == "nlp-087":
            row["question"] = (
                "结合注意力打分图和位置函数页，解释只按Q/K内容打分缺少哪类信息，以及位置函数如何补充它。"
            )
        if row["id"] == "nlp-091":
            answer = "语言模型依据历史预测后续词；GPT每个位置只依赖过去的信息。两者都按历史条件进行预测，因此不能把未来词作为该位置可用的信息。"
        row["reference_answer"] = answer
        diagram_ids = {"nlp-025", "nlp-048", "nlp-053", "nlp-057", "nlp-058", "nlp-059", "nlp-034", "nlp-087"}
        row["requires_image"] = row["id"] in diagram_ids
        row["review_checks"] = [
            {"kind": "ambiguity", "finding": "题干限定课件范围；答案可改写，按得分点裁决"},
            {
                "kind": "conditions",
                "finding": "拒答题缺条件为测试目标，单列"
                if category == "unanswerable"
                else "无需未给定的数值输入",
            },
            {
                "kind": "evidence",
                "finding": "全部证据在当前40页；图示题须核对页图"
                if row["gold_evidence"]
                else "需人工确认当前范围无证据",
            },
            {"kind": "answer", "finding": "代理整理的答案草稿，未获人工确认"},
            {"kind": "content_check", "finding": CONTENT_CHECKS[row["id"]]},
        ]
        if row["id"] == "nlp-034":
            row["review_checks"].append(
                {
                    "kind": "revised",
                    "finding": "已改写：不再把X/Y结构或长度相同当成线性链CRF的充分判据。核对原图的一维标签链。",
                }
            )
        if row["id"] == "nlp-049":
            row["review_checks"].append(
                {"kind": "revised", "finding": "去掉隐藏状态保证无损保存全部历史的过强表述。"}
            )
        if category == "multi_hop":
            row["review_checks"].append(
                {"kind": "reasoning", "finding": "属于2–4段证据整合，不是数值推导或模型性能证明。"}
            )
        for e in row["gold_evidence"]:
            actual = store.rows(
                "SELECT metadata FROM pages WHERE document_id=? AND page=?", (e["document_id"], e["page"])
            )[0]
            e.update(
                source_sha256=store.document(e["document_id"])["sha256"],
                printed_slide=json.loads(actual["metadata"]).get("printed_slide_number"),
                image_url=f"/api/documents/{e['document_id']}/pages/{e['page']}/image",
                url=f"/api/documents/{e['document_id']}/file#page={e['page']}",
            )
        row["automatic_issues"] = validate_qa(row, store, scope)
        row["max_score"] = sum(p["weight"] for p in row["scoring_points"])
        rows.append(row)
    duplicates = []
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            if SequenceMatcher(None, folded(a["question"]), folded(b["question"])).ratio() >= 0.82:
                duplicates.append([a["id"], b["id"]])
    overlaps = [
        ["nlp-043", "nlp-048"],
        ["nlp-049", "nlp-054"],
        ["nlp-053", "nlp-054"],
        ["nlp-057", "nlp-087"],
        ["nlp-056", "nlp-077"],
        ["nlp-049", "nlp-077"],
        ["nlp-077", "nlp-086"],
    ]
    for row in rows:
        partners = sorted({q for pair in overlaps if row["id"] in pair for q in pair if q != row["id"]})
        if partners:
            row["review_checks"].append(
                {"kind": "overlap", "finding": "知识点相关但所问不同：" + ", ".join(partners)}
            )
    material = {
        "schema": "gold-review-v1",
        "created_at": now(),
        "index_id": expansion_settings(s).index_id,
        "scope_pages": sorted(
            [{"document_id": d, "page": p} for d, p in scope], key=lambda p: (p["document_id"], p["page"])
        ),
        "items": rows,
        "recommended_ids": RECOMMENDED,
        "near_duplicate_candidates": duplicates,
        "concept_overlap_pairs": overlaps,
        "note": "Recommendation and source checks are agent work; all26 require explicit human decisions.",
    }
    material["material_hash"] = fingerprint({k: v for k, v in material.items() if k != "created_at"})
    (root / "materials.json").write_text(json.dumps(material, ensure_ascii=False, indent=2), "utf-8")
    print(
        json.dumps(
            {
                "questions": len(rows),
                "recommended": len(RECOMMENDED),
                "recommended_categories": dict(
                    collections.Counter(r["category"] for r in rows if r["recommended"])
                ),
                "refusal": sum(r["category"] == "unanswerable" for r in rows),
                "material_hash": material["material_hash"],
                "near_duplicates": duplicates,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
