# NLP 全课程知识图谱

覆盖12讲；扫描890页文本；处置891个物理页。

271个规范概念，205条语义关系。

graph.json 的 nodes/edges 是概念与语义关系；课程层级保存在 chapters 中。
graph.graphml 和 CSV 包含课程/章节/概念及两种边，relation_kind 区分 membership 与 semantic。
semantic.graphml 仅包含概念与语义关系，可用于检查真实的语义连通性。
sources.json 保存课件原文、文件SHA-256与页码；evidence.start/end 为原文字符偏移。
pages.json 逐页记录内容分类、概念命中与空白页；并非声称每页都包含可抽取语义关系。
quality-audit.json 保存发布检查与候选处置，build-usage.json 保存本地模型账本统计。
模型交叉核验与规则筛选不等于形式化语义证明；原课程实验成绩仍对应原冻结版本。
