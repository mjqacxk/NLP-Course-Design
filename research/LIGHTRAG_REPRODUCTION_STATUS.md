# 原论文方法复现与课程迁移状态

原论文Guo等，LightRAG: Simple and Fast Retrieval-Augmented Generation，Findings EMNLP2025，DOI10.18653/v1/2025.findings-emnlp.568；[ACL](https://aclanthology.org/2025.findings-emnlp.568/)，[官方仓库](https://github.com/HKUDS/LightRAG)。原论文全文已存research/sources，附录9.1核对GPT-4o-mini、1200分块、gleaning1、四领域各125题及交换答案顺序的四维LLM偏好评估。

本工程官方1.5.7存档提交28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c；早期参考提交eeded24b42b518a3dfbb96276b3afee1e613cc6f。没有证据证明后者就是发表结果对应提交。原模型/Embedding精确快照、公开基准资源与历史依赖尚未全部齐备；未运行原论文公共基准，因此不声称完整复现论文结果。

课程迁移已真实构图40页239实体254关系，使用DeepSeek/BGE，与论文模型和数据不同；structure900/overlap100、gleaning0及mix模式属于当前工程配置。功能、持久化、来源、离线契约可验证，不替代人工语义质量和正式效果比较。现代版本运行成功不是原论文结果复现。

B研究赛道材料暂按内部研究报告准备，具体赛事模板与统计要求尚未提供，不猜测。下一步冻结人工Gold、批准课程基线，再据误差决定一个可检验改进。公共基准方法复现应在独立环境/预算记录资源缺项和补丁。

图表与报告流程工具出处：Kassis, T., Agarwal, V., He, Y., Patel, D., Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. [DOI](https://doi.org/10.48550/arXiv.2609.00065)。本轮重查arXiv元数据，未见期刊版本；该工具出处不是本项目实验结果来源。
