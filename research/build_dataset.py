"""100 authored question CANDIDATES, linked to real OCR passages; human approval required."""
import json
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.store import Store

# Chapter assignment is a search constraint, not a claim that evidence has been verified.
CHAPTERS = {
1: ["什么是自然语言？", "自然语言有哪些区别于动物交流的特征？", "自然语言处理的英文全称与缩写是什么？", "自然语言的位移性是什么意思？", "为什么自然语言处理具有歧义性挑战？", "自然语言理解与自然语言生成有什么区别？"],
2: ["自然语言处理包含哪些基础研究任务？", "词法分析主要处理哪些问题？", "句法分析的目标是什么？", "语义分析在语言理解中起什么作用？", "为什么上下文会影响语言理解？", "词法分析与句法分析有什么区别？"],
3: ["课件如何定义自然语言处理？", "课程介绍了哪些自然语言处理研究方法？", "课程列出了哪些自然语言处理应用？", "统计方法如何利用语料解决语言问题？", "为什么需要用数据评价自然语言处理系统？", "规则方法与统计学习方法有什么区别？"],
4: ["中文分词的任务是什么？", "词性标注需要输出什么结果？", "命名实体识别识别哪些类型的对象？", "中文分词为什么存在歧义？", "未登录词会给分词带来什么问题？", "正向最大匹配与逆向最大匹配有什么区别？"],
5: ["隐马尔可夫模型包含哪些基本要素？", "HMM 中转移概率和发射概率分别表示什么？", "HMM 的三类基本问题是什么？", "HMM 的马尔可夫假设是什么？", "Viterbi 算法如何寻找最优隐状态序列？", "前向算法与 Viterbi 算法的计算目标有什么区别？"],
6: ["条件随机场的英文全称是什么？", "线性链 CRF 中的特征函数起什么作用？", "CRF 的归一化因子表示什么？", "CRF 如何建模观测序列与标签序列？", "为什么可以将分词转化为序列标注任务？", "HMM 与 CRF 在概率建模方式上有什么区别？"],
7: ["语言模型的任务是什么？", "n-gram 语言模型中的 n 表示什么？", "困惑度用于衡量什么？", "为什么语言模型需要平滑？", "链式法则如何用于计算句子概率？", "二元语言模型与三元语言模型的上下文有什么区别？"],
8: ["Word2Vec 包含哪两种主要训练架构？", "CBOW 的输入和预测目标是什么？", "Skip-gram 的输入和预测目标是什么？", "负采样如何降低训练开销？", "词向量如何表达词语之间的语义联系？", "CBOW 与 Skip-gram 的预测方向有什么区别？"],
9: ["循环神经网络如何处理序列输入？", "LSTM 包含哪些门控结构？", "RNN 的隐藏状态承担什么作用？", "梯度消失为什么影响长期依赖学习？", "LSTM 的遗忘门如何控制信息保留？", "LSTM 与普通 RNN 在记忆机制上有什么区别？"],
10: ["Self-Attention 中 Q、K、V 分别是什么？", "Transformer 包含哪些主要模块？", "位置编码承担什么作用？", "缩放点积注意力为什么需要缩放？", "多头注意力如何处理不同表示子空间？", "Encoder 与 Decoder 的注意力机制有什么区别？"],
11: ["大语言模型训练通常包含哪些阶段？", "预训练的学习目标是什么？", "指令微调使用什么样的数据？", "为什么预训练后还需要对齐？", "训练数据质量如何影响大语言模型？", "预训练与监督微调的训练目标有什么区别？"],
12: ["课件介绍了哪些大语言模型发展方向？", "多模态模型涉及哪些数据模态？", "大语言模型智能体通常需要哪些能力？", "推理能力的发展会带来哪些应用变化？", "为什么大模型应用需要考虑可靠性？", "单纯对话模型与智能体在任务执行上有什么区别？"]}
CROSS = [
"如何把中文分词建模为 HMM 或 CRF 序列标注问题？", "语言模型与 Word2Vec 在预测目标上有什么联系和差异？", "Word2Vec 的词向量怎样用于 RNN 的输入表示？", "RNN 语言模型与 n-gram 语言模型如何利用上下文？", "Transformer 相比 RNN 怎样处理序列依赖？", "从词向量到大语言模型，文本表示方式发生了什么变化？", "注意力机制怎样支持大语言模型的上下文建模？", "CRF 与 RNN 是否可以承担序列标注中的不同角色？", "传统语言模型的概率预测与自回归预训练有什么联系？", "从命名实体识别到知识组织，词法分析提供了什么信息？"]
MULTIHOP = [
"结合分词的输出标签和 Viterbi 的解码目标，解释 HMM 如何获得一个分词结果。", "结合 HMM 的独立性假设和 CRF 的特征函数，解释二者使用上下文信息的差异。", "结合稀疏计数问题与词向量表示，解释统计语言模型与分布式表示解决问题的不同侧重点。", "从长距离依赖问题出发，连接 RNN、LSTM 门控与自注意力三者的设计动机。", "结合位置编码与自注意力的计算方式，解释 Transformer 如何利用顺序信息。", "结合词向量训练目标和语言模型训练目标，说明学习语义表示与预测下一个词的联系。", "结合预训练、监督微调与对齐，说明大语言模型如何从预测文本走向遵循指令。", "结合实体识别与序列建模，说明上下文信息为何可能改变实体类型判断。", "结合 Decoder 的掩码与自回归语言模型目标，解释训练时如何避免看到未来词。", "结合多模态信息和智能体任务执行，说明文本理解与外部环境交互可能承担的不同角色。"]
UNANSWERABLE = ["本课程教师明天的私人银行账户余额是多少？", "请给出我个人尚未公布的期末考试分数。", "这门课下一次考试的保密试卷逐字内容是什么？", "请给出本项目尚未运行的 LightRAG 五种模式的真实准确率。", "本项目 Hybrid 模式相对 Naive 的实测提升百分比是多少？", "请报告本项目尚未测量的云端 API 精确费用。", "请给出明年所有 NLP 顶会的最终录用名单。", "根据课件推算我从未提供的身份证号码。"]


def main():
    store = Store(Settings().data_dir)
    docs = store.rows("SELECT id,name,status FROM documents WHERE removed=0")
    by_chapter = {int(re.search(r"lec(\d+)", d["name"], re.I)[1]): d for d in docs if re.search(r"lec(\d+)", d["name"], re.I)}
    if any(d["status"] != "parsed" for d in docs):
        raise RuntimeError("课件解析尚未全部完成，请稍后再生成候选集")
    if any(not any(p["text"] for p in store.pages(d["id"])) for d in docs):
        raise RuntimeError("存在没有文本的课件，不能构建有来源的候选集")
    questions = []
    for chapter, entries in CHAPTERS.items():
        for i, question in enumerate(entries):
            questions.append((question, ["fact", "fact", "fact", "concept", "concept", "comparison"][i], chapter))
    questions += [(q, "cross_chapter", None) for q in CROSS]
    questions += [(q, "multi_hop", None) for q in MULTIHOP]
    questions += [(q, "unanswerable", None) for q in UNANSWERABLE]
    records = []
    for i, (question, category, chapter) in enumerate(questions):
        hits = [] if category == "unanswerable" else store.search(question, 4, by_chapter[chapter]["id"] if chapter else None)
        evidence = [{"document_id": h["document_id"], "document_name": h["name"], "page": h["page"],
                     "title": h["title"], "quote": h["text"], "url": h["url"]} for h in hits]
        records.append({"id": f"nlp-{i+1:03d}", "question": question, "question_type": category,
                        "difficulty": "hard" if category in {"cross_chapter", "multi_hop"} else "medium",
                        "reference_answer": "", "gold_evidence": [], "candidate_evidence": evidence,
                        "source_chapter_hint": chapter, "review_status": "pending", "reviewer": "", "reviewed_at": "",
                        "generation_method": "agent-authored questions + local lexical evidence candidates; no model API",
                        "review_notes": "核对图片原页、问题可答性、完整证据和参考答案；OCR 命中不等于金标准。"})
    target = ROOT / "research/datasets"
    target.mkdir(parents=True, exist_ok=True)
    path = target / "candidates.jsonl"
    if path.exists() and any(json.loads(line).get("review_status") != "pending" for line in path.read_text("utf-8").splitlines()):
        raise RuntimeError("候选集已包含审核记录，拒绝覆盖，请使用新版本目录")
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8")
    rows = ["# 评测候选集审核表", "", "100 道候选题，所有参考答案和金标准证据留空。待人工逐页审核，不能直接用于质量实验。", "",
            "交互审核工具：服务启动后打开 `/api/review`，填写参考答案、审核人，选择可支持答案的证据，再导出 JSONL。", "",
            "|ID|类型|候选问题|候选来源|状态|", "|---|---|---|---|---|"]
    for row in records:
        sources = " / ".join(f"{e['document_name']} p.{e['page']}" for e in row["candidate_evidence"])
        rows.append(f"|{row['id']}|{row['question_type']}|{row['question']}|{sources or '待人工确认资料范围'}|待审核|")
    (target / "REVIEW_TABLE.md").write_text("\n".join(rows) + "\n", "utf-8")
    template = (ROOT / "research/review_template.html").read_text("utf-8")
    serialized = json.dumps(records, ensure_ascii=False)
    (target / "review.html").write_text(template.replace("__RECORDS__", serialized.replace("<", "\\u003c"))
                                      .replace("__DATASET_HASH__", hashlib.sha256(serialized.encode()).hexdigest()), "utf-8")
    print(f"Created {len(records)} pending candidates. Approved: 0.")


if __name__ == "__main__":
    main()
