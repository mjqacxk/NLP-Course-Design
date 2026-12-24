"""Render the two research deliverables from captured, traceable current records."""

import hashlib
import json
from pathlib import Path

from backend.completion_status import course_progress, paper_progress
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT
from research.reproduction_io import now, write_json

SOURCES = ('method_alignment.json', 'local_preflight_validation.json', 'preflight_audit.json',
           'graphrag_local_status.json', 'rq_local_status.json', 'full_corpus_pointer.json',
           'paper_study_status.json', 'paper_recomputed_results.json', 'native_ablation_probe.json',
           'candidate_mechanism_spec.json', 'development_selector_status.json', 'development_recomputed_analysis.json',
           'development_mechanism_audit.json', 'validation_study_status.json', 'validation_analysis_protocol.json',
           'secondary_benchmark_resources.json', 'secondary_reader_preflight.json', 'secondary_model_preselection.json',
           'local_runtime_profile.json', 'engineering_validation.json', 'legal_incremental_status.json',
           'paper_questions_status.json', 'local_scheduler.json',
           'related_work/mechanism_comparison.json', 'related_work/citation_validation.json',
           'confirmation_execution_preparation.json', 'sleep_timeout_recovery.json',
           'validation_sleep_timeout_recovery.json', 'course_transfer_preparation.json',
           'development_recovery_bundle.json', 'browser_acceptance.json', 'update_interruption_recovery.json',
           'local_execution_accounting.json')


def cell(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(map(cell, headers)) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |'] +
                     ['| ' + ' | '.join(map(cell, row)) + ' |' for row in rows])


def difference(value):
    interval = value.get('ci97_5')
    return f"{value['mean_difference'] * 100:+.2f}；97.5%区间[{interval[0] * 100:+.2f}, {interval[1] * 100:+.2f}]" if interval else '尚无完整估计'


def render(inputs, stamp, snapshot):
    state = inputs['live_paper_task_counts']
    validation = inputs['validation_study_status.json']
    analysis = inputs['development_recomputed_analysis.json']
    development = inputs['development_selector_status.json']
    tests = inputs['engineering_validation.json']['tests']
    profile = inputs['local_runtime_profile.json']
    corpus = inputs['full_corpus_manifest']
    course_prep = inputs['course_transfer_preparation.json']
    materials = course_prep['source_inventory']
    course = inputs['course_progress']
    recovery = inputs['validation_sleep_timeout_recovery.json']
    delivery = inputs['development_recovery_bundle.json']
    browser = inputs['browser_acceptance.json']
    browser_passed = sum(row['passed'] for row in browser['checks'])
    update_recovery = inputs['update_interruption_recovery.json']
    usage = inputs['local_execution_accounting.json']
    sources = f'本报告生成于 {stamp}。输入快照：`{snapshot}/inputs.json`；源码与数据指纹见同目录 `manifest.json`。刷新报告不会新增模型调用，也不改变冻结研究输入。'
    domain_rows = []
    for domain, original in corpus['domains'].items():
        dense = inputs.get('public_index_' + domain + '_dense.json', {})
        graph = inputs.get('public_index_' + domain + '_graph.json', {})
        gr = inputs.get('graphrag_public_' + domain + '.json', {})
        domain_rows.append([domain, original['documents'], original['chunks'], dense.get('indexed_chunks', '未开始'),
                            graph.get('indexed_chunks', '未开始'), gr.get('extracted_chunks', '未开始'),
                            gr.get('community_reports', 0)])
    paper = f'''# LightRAG 本地条件复现报告（进行中）

**状态：完整复现尚未完成。** 当前已通过真实小规模运行链，完整公共语料索引仍在构建，正式结果记录 {state['finished_tasks']}/{state['planned_tasks']}（读取实际任务表）。本报告不宣称复现原论文数值。

{sources}

## 研究范围与参照

参照[LightRAG正式论文](https://aclanthology.org/2025.findings-emnlp.568/)的四领域、五方法、核心消融及成本/更新实验结构。项目使用本地Qwen3-4B、BGE-M3 FP16和官方现代LightRAG1.5.7。原论文的原始500题、发表结果对应提交和精确模型快照仍未确认；再生成综合题单列来源。

## 已实际执行的运行链

{table(['项目', '实际证据', '范围'], [
 ['LightRAG共享图谱', '200段原文；1103实体、1102关系、24孤立实体', '已暴露开发输入'],
 ['五种模式', '25次检索均带原文，25份答案格式与引用身份有效', '每模式5次；不是独立正确率验收'],
 ['GraphRAG0.3.6', '8段、62节点、57边、9份社区报告、2次原生Map/Reduce查询', '独立官方基线的小规模预演'],
 ['RQ-RAG', '作者7B训练权重；2题、26条有效路径；50次推理', '非oracle选择；不是普通改写替代'],
 ['恢复', '重载后返回相同7段hybrid原文；1428条主回执与50条RQ回执重放', '0新增请求；与严格全库重建分别记录']])}

默认配置曾有2/25次检索缺少原文；统一800实体/800关系/4000总上下文后25/25通过。RQ100输出上限出现2条截断路径，256上限通过。两种配置的原始失败和用量均保留。

## 完整语料与当前进度

语料版本 `{inputs['full_corpus_pointer.json']['id']}`，固定公共修订、177份文档、8609个Chunk，cl100k_base1200分块、重叠100。文档和Chunk数是已取得数据量，不能当作已完成构图量。

{table(['领域', '文档', '计划Chunk', '向量已建', 'LightRAG已建', 'GraphRAG已抽取', '社区报告'], domain_rows)}

再生成综合题 {inputs['paper_questions_status.json']['questions']}/500。按125题/领域的用户—任务网格、每份文档固定摘录与分层摘要逐步生成，已生成部分保留输入和回执。重复槽位保留并标记，不按方法成绩替换题目；这些问题没有人工事实参考答案。

## 版本、模型和关键偏离

{table(['项目', '本地实际设置及偏离'], [
 ['LLM', 'Qwen/Qwen3-4B-GGUF bc640142c66e1fdd12af0bd68f40445458f3869b；Q4_K_M；非思考；8192上下文'],
 ['Embedding', 'gpustack/bge-m3-GGUF 2d48f1737679ad900d5c26c5aad5410e9c70fdca；FP16、CLS、1024维；不声称与云服务向量等价'],
 ['LightRAG', '1.5.7固定28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c；172个Python源文件与参照在统一换行后匹配'],
 ['抽取', 'gleaning=1；JSON约束；每轮最多12实体、12关系；与原元组模板不同'],
 ['RQ', 'chiminchan/rq_rag_llama2_7B 60e44052eb41e5571e96ba8343f4d5f82bb27046；本地Q4；4096上下文；原树深度2；256输出'],
 ['RQ分词', '作者legacy=False的HF整数Token输入；补充基础分词器的精确原始一致性未确认'],
 ['GraphRAG', '官方0.3.6，独立抽取/合并/摘要/Leiden/报告/GlobalSearch；JSON适配及LanceDB0.14兼容偏离'],
 ['摘要配置阶段', f"后续摘要输入4000；模型上下文8192；配置{profile['id']}。Mix76块和验证224段前缀保留旧阶段记录"],
 ['分词预算', '语料及受控回答cl100k_base；官方内部预算o200k_base；这些Token口径分别报告']])}

旧前缀严格缓存重建没有通过：官方描述集合跨进程序列化顺序变化，导致部分文本没有完全相同的旧向量请求。原图、成功回执、失败日志与配置切换点全部保留，不以近似文本替代精确输入。Mix另有1次进程中断时无回执请求，继续保留8192输入Token和1次尝试的最坏预留；原生增量日志恢复后85块提交。

后续一次系统休眠造成原生抽取超时，Windows日志明确记录“按钮或合盖”。该次后来收到完整、格式有效且已计账的迟到响应；禁止网络的缓存复用检查通过。用户确认调整电源设置后，从126块恢复至130块，4个未提交块完成；新增LLM请求0、本地Embedding请求31，旧账本行全部不变。超时日志、睡眠事件和恢复前图谱均已归档，原先那1次未知请求继续保留预算。这是一次恢复验收，不代表581块完整索引已完成。

验证共享图谱另一次休眠后从 {recovery['committed_documents_before']} 恢复至 {recovery['committed_documents_after']} 段；成功迟到回执未重发，原 {recovery['successful_ledger_rows_before']} 条账本行不变。为完成该段另执行 {recovery['additional_requests']['llm']} 次补充抽取、{recovery['additional_requests']['embedding']} 次Embedding。原始记录：`{recovery['archive']}/recovery.json`。睡眠期间的墙钟延迟单列。

Codex更新时另有一次本地进程退出，验证图谱从 {update_recovery['committed_documents_before']} 恢复到 {update_recovery['committed_documents_after']} 段。未收到响应的请求继续保留 {update_recovery['retained_input_tokens_unknown']} 输入及 {update_recovery['retained_output_tokens_unknown']} 输出Token预留，恢复另记1次抽取、2次Embedding。原始成功账本行与检查点通过校验，模型服务与串行队列已恢复。

## 正式主表、消融与更新

原生主实验2500答案、1500消融答案、7000项双顺序评判，共11000项；另列统一阅读器2500答案、4000项评判，总计17500任务槽。原生模板与受控设计分开，AB/BA盲化、Tie、顺序冲突、失败分母与来源簇区间均保留。偏好胜率不称事实准确率。

当前正式已记录 {state['finished_tasks']} 项，尚未形成可报告的四域主表或消融成绩。Local/Global及去原文控制路径已在真实存储上核查；去原文时保留16实体、18关系，原文从7块降至0，这不是独立的消融效果结果。

Legal47文档/重载/追加47文档的独立执行器已准备，实际已建 {inputs['legal_incremental_status.json']['indexed_chunks']}/4383块。完整重建、前缀、追加、探针分别计账，不把普通分批构图当作更新实验。

## 资源和工程验收

小规模预演按原始回执SHA去重为1698次实际请求；包含两种RQ上限的正负结果。后续索引使用各自账本，向量和图谱共享的同一账本不能重复相加。模型请求与17500个实验任务不是同一个分母。新增云端调用及付费API费用均为0。

本地路线当前已核验 {usage['unique_successful_requests']} 份唯一成功响应，跨续跑目录的 {usage['duplicate_successful_receipt_copies']} 份相同回执只计一次。逐角色用量如下。

{table(['模型角色', '成功请求', '输入Token', '输出Token'], [[role, row['requests'], row['input_tokens'], row['output_tokens']] for role, row in usage['known_usage_by_model_role'].items()])}

未知/在途预留合计 {usage['reserved_input_tokens']} 输入、{usage['reserved_output_tokens']} 输出Token，原请求次数继续占预算。用量清单 `research/completion/local_execution_accounting.json`逐份绑定成功回执及来源账本。当前口径覆盖M1–M6本地路线、两种RQ输出上限和验证迁移，其他历史组件实验沿用各自报告。墙钟记录包含休眠及中断，电费尚未测量。

最近完整回归 {tests['passed']}通过、{tests['skipped']}跳过；新功能另有定向检查。原12份PDF、891页目录、890页OCR及8页语义、5页线上、40页研究索引保留。浏览器已实际完成 {browser_passed} 项核心检查，覆盖原文检索、原图翻页、PDF跳转、实体/关系点击、会话恢复、键盘焦点和390像素窄屏。操作记录和截图见 `research/completion/browser_acceptance.json`。

开发证据包 `{delivery['id']}` 已从干净目录核对 {delivery['verified_manifest_files']} 个文件，重算 {delivery['outcomes']} 份真实答卷和引用，全部指标与原记录一致，网络请求0。包内附代码、依赖锁定、语料证据、回执和已有图谱，无密钥或模型权重。该验收覆盖已暴露开发数据，正式主表的可移交包随正式结果生成。

## 未完成的验收

四域完整索引与500道综合题、正式主比较和消融、Legal成本/更新、正式结果重算与移交均需继续实做。主要运行入口为 `research.public_full_index`、`research.graphrag_public`、`research.paper_local_study`、`research.paper_results`，串行调度入口为 `scripts/run_local_research_queue.ps1`。当前阶段完成不升级为严格数值复现。
'''
    metrics_rows = [[name, f"{values['answer_f1']:.4f}", f"{values['support_f1']:.4f}", values['failures']]
                    for name, values in development['methods'].items()]
    prereg = inputs['validation_analysis_protocol.json']
    related = inputs['mechanism_comparison.json']
    related_rows = [[f"[{row['method']}]({row['url']})", row['locator'], row['mechanism'], row['project_difference']]
                    for row in related['comparisons']]
    improvement = f'''# LightRAG 针对性改进报告（开发与验证进行中）

**结论：候选已接入真实官方共享图谱检索，独立有效性尚未建立。** 开发20题上相对原版有正向信号；相对简单修复的区间包含0，三个消融均未降低答案F1，引用支持指标还有退步。

{sources}

## 问题与实现

目标是减少同名来源选错和跨文档证据链缺失。查询适配层读取真实实体、关系、原文Chunk与来源；不重写生产图谱，不访问参考答案、支持事实或问题类型标签，不新增生成请求。

候选源码SHA256：`{inputs['candidate_mechanism_spec.json']['source_sha256']}`。实体身份分数为 `2×精确标题匹配 + 归一化BM25 − 4×查询类型冲突`；选择效用为 `8×未覆盖查询身份 + 归一化BM25 + 0.75×来源见证扩展`。候选池合并身份来源、官方检索原文和一跳邻居所属原文，统一4来源/4000 Token。

来源约束只核对原句是否同时出现边的两个端点及邻居是否出现在其来源中，**不证明关系语义成立**。图谱规模、接口接入和模式切换不当作算法创新。

## 开发数据与实际结果

20道已暴露比较型问题，共用200段真实原文共享图谱；9方法、180份答案、失败0。所有方法共用Qwen3-4B、同一强阅读器、向量模型、上下文上限及引用格式。

{table(['方法', '答案F1', '支持标注F1', '失败'], metrics_rows)}

{table(['预设比较', '答案F1差值，百分点'], [[f'候选 − {baseline}', difference(value)] for baseline, value in analysis['primary_comparisons'].items()])}

候选对简单修复的支持标注F1差值为 {difference(analysis['citation_support_noninferiority']['pairs']['simple_title'])} 个百分点，−2个百分点非劣界尚未通过。这是与发布方支持标注的一致性，不是完整事实蕴含判断。

7/20题选择了官方候选池及锚点之外的新图谱原文。去桥接改变10题排序、6题答案或引用，但平均答案F1差为0；去消歧和去来源约束没有改变这批题的选择与回答。该批没有桥接型问题，不能据此推断桥接问题上的贡献。

## 新验证与独立确认

新验证集版本 `1fe438aa08a4a68c93468b5d`，比较/桥接各100题，1919段跨问题共享原文。Hotpot固定修订 `1908d6afbbead072334abe2965f91bd2709910ab`，排除历史已读候选标题、原文、题目及近重复。标签来自发布方，经自主结构核对，不称项目人工Gold。

当前向量 {validation['dense_documents']}/1919、图谱 {validation['graph_documents']}/1919、答案 {validation['outcomes']}/1800。完整建图和原文来源核对后才生成答案，当前没有独立测试分数。

统计方案 `{prereg['id']}` 在验证答案为0时预注册。先完成验证、独立重算和有限候选选择，再冻结最终源码与测试规模，之后才读取新主测试和外部题。主测试至少500题；以验证来源簇估计5个百分点差值的80%检验能力，必要时预先增加到2000题；超过上限须在看新题前另定协议。该规划不保证能检出真实2个百分点差值。

确认门槛保持：候选对原版及简单修复的97.5%配对区间下界均大于0，对原版点估计至少+2个百分点；引用支持非劣界−2个百分点；至少一项机制消融得到支持并控制三项选择；强文本基线、第二基准、第二模型及课程迁移都报告。模型失败保留分母，不以持续加题追求显著。

数据入口 `research.confirmation_acquisition` 已支持来源隔离、版本/截断检查、有限公共页面读取、原始结果保存与断点恢复。当前真实前置条件检查仍拦截两种新数据入口，新主测试读取0。拒答不混入可答题分母，课程自主审核参考始终标Silver。

独立确认执行器 `research.confirmation_study`、只读调度器与 `research.confirmation_analysis`已通过{inputs['confirmation_execution_preparation.json']['offline_tests']['tests']}项定向离线检查，并接入串行队列。它们分别完成共享语料构建、九方法推理、相同证据的第二阅读器、回执核对与统计重算；推理执行器不解析参考答案。已在当前工作区再次验证两个来源的数据/实验入口均于前置条件处停止，没有读取新题或调用模型。执行器的离线通过不计作独立实验通过。

## 外部基准、模型与课程

2Wiki官方修正数据包、别名与v1.1评测脚本已取得，实际解析题目0。外部200题预设四类型各50；使用有标签dev划分，不称隐藏测试。官方Joint F1包含答案、支持句与推理三元组，缺少三元组输出时保留未测，不能直接套用Hotpot联合指标。

不同家族Phi-4-mini Q4_K_M完成6次已暴露输入的本地格式预检，输入8752、输出356 Token，6次可解析、5份有引用。中文课件页只返回“缺乏”且无引用，未形成可用解释。该预检不作为跨模型准确率或中文能力证明；主测试固定200题子集的第二模型结果尚未执行。

课程迁移已核对 {materials['course_documents']} 份课件的 {materials['candidate_pages']} 张候选页，保留 {materials['original_previews_verified']} 张原页预览（含 {materials['reserved_refusal_source_pages']} 张留出页）。筛出 {materials['textual_pages']} 张文本检索页、{materials['drafting_pages']} 张可出题页；{materials['mixed_page_text_masks']} 张混排页只纳入可核对的原文，{materials['ocr_line_transcriptions']} 处误识别另存校订。重合课件页和依赖图示、公式或表格的内容单独排除；原OCR保留。

当前冻结可答Silver {course['answerable_silver_frozen']}/50、指定缺页拒答 {course['refusals_frozen']}/20，问答 {course['answers_recorded']}/630。120个文本出题槽与两种核验提示已准备。核验共享本地模型权重，属于自主审核Silver；拒答单列，未将图示题算进文本题。完成200题验证并冻结候选后，由串行队列启动出题，再用统一九方法和匿名双提示评分。课程阶段没有可报告的独立效果分数。

## 相关工作与贡献范围

已针对三个先行方法核查正式论文全文、出版方元数据，并交叉查询OpenAlex与CrossRef；这是定向方法对照，不是穷尽式新颖性检索。CatRAG已核实为2026年ACL Findings正式发表，预印本与正式版计同一工作。

{table(['工作', '方法位置', '已有机制', '与当前实现的区别'], related_rows)}

这些区别是对论文与当前源码的分析，不是已运行的同条件性能比较。实体锚定、图谱扩展、路径检索和零额外生成的证据加权都已有先例。当前可检验贡献定位为“LightRAG上的低成本来源约束适配与独立实证”，仍待新数据验证；不能凭实现不同认定原创性，也没有HippoRAG2、PropRAG或CatRAG的同条件成绩支持优于它们。

现阶段最重要的反证是简单修复可能已经解释大部分增益，以及来源约束并不等同关系蕴含。三篇已读论文的12道示例题指纹和23个相关标题已纳入后续选题排除库，最终测试不会把这些已见示例重新算作新题。

参考文献保存在 `research/completion/related_work/references.bib`，5条结构校验通过。PropRAG页码采用出版方PDF和BibTeX的6212–6227，已记录CrossRef不一致；HippoRAG2的PMLR记录未提供DOI，保持空缺。报告生成快照同时保存文献表、机制对照和对应指纹。

软件与研究流程引用：[Scientific Agent Skills](https://arxiv.org/abs/2609.00065)仅用于说明文献元数据核验流程的工具来源，不作为检索算法或实验有效性的证据。

下一步完成200题验证并分析各类型错误；只有新主测试满足上述门槛才写“改进有效”。现有正向开发成绩、退步、无效消融和失败均保留。所有当前工作使用本地算力，新增付费API为0。
'''
    return {'PAPER_REPRODUCTION_REPORT.md': paper, 'LIGHTRAG_IMPROVEMENT_REPORT.md': improvement}


def main():
    inputs, fingerprints = {}, {}
    folder = ROOT / 'research/completion'
    paths = [folder / name for name in SOURCES]
    paths += [p for pattern in ('public_index_*.json', 'graphrag_public_*.json') for p in folder.glob(pattern)
              if not p.name.endswith('_pointer.json')]
    for path in paths:
        raw = path.read_bytes()
        inputs[path.name] = json.loads(raw)
        fingerprints[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    bibliography = folder / 'related_work/references.bib'
    fingerprints[bibliography.relative_to(ROOT).as_posix()] = hashlib.sha256(bibliography.read_bytes()).hexdigest()
    corpus = ROOT / inputs['full_corpus_pointer.json']['folder'] / 'manifest.json'
    raw = corpus.read_bytes()
    inputs['full_corpus_manifest'] = json.loads(raw)
    fingerprints[corpus.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    task_board = paper_progress(ROOT)
    inputs['live_paper_task_counts'] = {key: task_board[key] for key in ('finished_tasks', 'failed_tasks', 'planned_tasks')}
    inputs['course_progress'] = course_progress(ROOT)
    observed = {name: content_hash(inputs[name]) for name in ('live_paper_task_counts', 'course_progress')}
    generator_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ident = content_hash({'sources': fingerprints, 'observed': observed, 'generator': generator_sha})[:24]
    snapshot = ROOT / 'data/reproduction_local/report_snapshots' / ident
    stamp = json.loads((snapshot / 'manifest.json').read_text('utf-8'))['generated_at'] if (snapshot / 'manifest.json').exists() else now()
    reports = render(inputs, stamp, snapshot.relative_to(ROOT).as_posix())
    write_json(snapshot / 'inputs.json', inputs)
    (snapshot / 'references.bib').write_bytes(bibliography.read_bytes())
    outputs = {}
    for name, text in reports.items():
        body = (text.strip() + '\n').encode('utf-8')
        (ROOT / 'docs' / name).write_bytes(body)
        (snapshot / name).write_bytes(body)
        outputs['docs/' + name] = hashlib.sha256(body).hexdigest()
    manifest = {'id': ident, 'source_sha256': fingerprints, 'observed_input_hashes': observed, 'report_sha256': outputs,
                'generator_sha256': generator_sha, 'generated_at': stamp,
                'scientific_scope_complete': False, 'independent_effect_confirmed': False,
                'new_model_requests': 0, 'paid_api_requests': 0}
    write_json(snapshot / 'manifest.json', manifest)
    write_json(folder / 'report_manifest.json', {**manifest, 'snapshot_folder': snapshot.relative_to(ROOT).as_posix()})
    print(json.dumps({'id': ident, 'reports': list(outputs), 'formal_tasks': task_board['finished_tasks'], 'new_model_requests': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
