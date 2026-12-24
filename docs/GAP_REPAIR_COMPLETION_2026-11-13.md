# 2026-11-13 生产修复与验收记录

本轮针对原审计 C01-C24 完成生产修复及回归验证，覆盖全课文本、图谱问答、逐条核验路径、数值试点与相关交互。原研究阅读器、原实验回答以及四组后续实验的结果和指针保留原样，新验收另存。

项目入口：[本地课程项目](http://127.0.0.1:8768/)。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_course_demo.ps1 -Port 8768
```

当前通用回答通过实际原文摘录发布，缺少可核对材料时说明缺口。模型对自由陈述的支持性判断仅作候选诊断；数值试点继续使用独立运算校验。这限制了无依据扩写，也保留了原文的 OCR 表现；摘录是否完整回答问题仍需单独评测。

**逐项处理结果**

| 审计项 | 处理与验收 |
| --- | --- |
| C01 归档后仍引用 | 候选、最终引用、证据和公开检索调试内容均检查状态与 PDF 指纹；图谱视图隐藏失效来源条目；归档和调试响应回归通过 |
| C02 修复换源未复查 | 共用最终来源检查；C1 改选失效 C2、计算期间归档、第一问来源在第二问期间归档均被拦截 |
| C03 有引用仍虚构 | 发布从格式检查升级为原文绑定；“BERT 参数 999 万亿”反例被排除，模型错误放行不能跳过保护 |
| C04 页约束依赖模板 | 文本与图谱均先限页；支持常见标点、文件名及范围表达；无法识别的页约束提示重写，不能退回全库回答 |
| C05 双问绕过限制 | 每个子问经过完整范围解析；第一问缺页时保留缺口，第二问可独立回答 |
| C06 并发历史混乱 | 保存用户消息 ID，按逻辑位置读取历史，同会话顺序执行；本地文本与图谱共用持久请求管理 |
| C07 失败无法重试 | 生产客户端分别记录失败、重试和缓存，研究客户端保留冻结策略；503 后再次成功且失败收据仍在 |
| C08 wheel 缺模块 | 包含 backend 与运行所需 research 模块；临时目录真实构建安装，工作区外导入和空项目健康接口 200 |
| C09 核心指标未重算 | 对照冻结 HTTP 输入与响应重放读者，重算模型指标与成对胜负，重执行规则；注入错误计数被拒绝 |
| C10 清单不完整 | 绑定 ready、来源、词法库、GraphML、向量与存储文件；文件变化时加载与再次 seal 均拒绝 |
| C11 并发临时文件冲突 | 生产写入使用独立临时文件，同工作区客户端共享锁；24 个并发写入及客户端初始化通过 |
| C12 失主任务挂起 | 绑定进程创建时间、服务实例和任务；存活 PID 但没有执行任务的记录转为中断 |
| C13 合并诊断失真 | 汇总 token、预算、用量与阶段耗时，逐项保留范围；100 与 200 合并为 300，缺页范围显示 0 |
| C14 修复后假报缓存 | 用实际调用差量统计缓存与用量，失败尝试也记录；空证据不假报回答缓存 |
| C15 元数据丢失 | SSE、后台请求与历史共用结构，校验状态、修复用量和分项诊断均可恢复 |
| C16 组合题库版本错误 | 240 题使用组合清单、组成版本和内容指纹；追加内容变化即改变组合 ID |
| C17 回放无自身指纹 | 新核对记录绑定回放自身、父结果和核对器；“999 正确”篡改导致不一致响应 |
| C18 依赖旧索引就绪 | 根据实际服务清单及模型健康独立判断；旧索引状态不再参与 |
| C19 重传不能恢复来源 | 去重前检查规范来源，失效时保留新上传、恢复路径，必要时解析；下载恢复为 200 |
| C20 无关规则拖垮练习 | 按所选规则链加载并分项显示可用性；bigram 来源失效时哈夫曼练习仍可计算 |
| C21 旧响应覆盖输入 | 输入变化时中止请求并更新版本，旧响应不能写回；延迟 Promise 测试及实际改数值计算通过 |
| C22 首事件前丢请求号 | 发送前保存请求号和问题快照，本地图谱也进入恢复流程 |
| C23 404 阻断提问 | 不存在的请求解除阻塞并恢复草稿；连接错误和执行中状态分别处理 |
| C24 enabled 冒充就绪 | 检查版本与 ready，未就绪时处理启动并复查；兼容 PowerShell 模块路径，冷启动及已有服务复用通过 |

**验收与复跑**

最终计数、执行日志和当前代码指纹见 [验收清单](E:/project/NLP课程设计/research/current_gap_fixes/acceptance.json)。真实调用包括 BERT、指定页、缺页、无法识别的页表达、图谱缺页、双问、两种图谱路径和数值试点，共 9 组。这是功能检查，不是独立准确率基准。

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/verify_review_workspace.py -q
npm --prefix frontend test
npm --prefix frontend run build
npm --prefix frontend run test:bundle
.\.venv\Scripts\python.exe -X utf8 -m scripts.verify_runtime_wheel
.\.venv\Scripts\python.exe -X utf8 -m research.verify_course_followup
.\.venv\Scripts\python.exe -X utf8 -m scripts.verify_live_gap_repairs
```

最后一条需要本地模型，使用生产缓存及预算账本。离线核对检查 162 个任务输出和 189 条请求账本，保留原有失败及中断；没有新增模型生成请求。旧反例脚本以复现旧问题为成功条件，不能当作修复后的通过脚本；当前回归位于 `tests/test_gap_repairs.py`。

证据包括 [后端日志](E:/project/NLP课程设计/research/current_gap_fixes/backend-regression.log)、[前端日志](E:/project/NLP课程设计/research/current_gap_fixes/frontend-regression.log)、[真实调用与恢复](E:/project/NLP课程设计/research/current_gap_fixes/live-verification.json)、[安装包验证](E:/project/NLP课程设计/research/current_gap_fixes/wheel-verification.json)、[规则页面](E:/project/NLP课程设计/research/current_gap_fixes/ui-rule-lab.png)、[原页高亮](E:/project/NLP课程设计/research/current_gap_fixes/ui-source-page.png)及 [研究核对指针](E:/project/NLP课程设计/research/followup-release.json)。

**研究边界**

R01-R07 保留为结论限制：回答完整度存在缺口；自动评判不是语义真值；组合题不是独立样本；结构化规则不等于自然语言推理；图谱相对强文本的稳定收益尚未证明；缩小复现仍有因素未分离；清理前后的回答收益需要新版本同题对照。

本轮完成工程保护、复算与版本区分，没有改写原 27 题、新页 120 题的负面结果，也没有把 Silver 改签人工 Gold。工程验收通过不能换算为教师 99-100 分，复杂问题的语义完整性仍需新来源评测。
