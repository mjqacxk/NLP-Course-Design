import audit from '../../research/withdrawn_evidence/summary.json'
import native from '../../research/withdrawn_evidence/native/summary.json'
import plan from '../../research/withdrawn_evidence/next_study.json'

const pp=(v:number)=>(100*v).toFixed(1)

export function WithdrawalStudy(){
  const counts=audit.eligible_counts
  const effect=audit.primary
  return <details><summary>复现后的思考 · 课件撤回，旧答案还会出现吗？</summary>
    <p>一份课件可以同时留下原文、实体描述和关系摘要。老师撤回课件时，这三处可能在不同时间更新。这里分别检查索引重载后的检索结果，以及应用沿用旧摘要时读者给出的答案。</p>
    <h3>官方索引撤回与重载</h3>
    <p>在四个独立副本中，分别调用 LightRAG {native.version} 的文档删除接口，再重新打开索引。撤回的 {native.expected_removed} 个原文片段移除了 {native.removed_text} 个，其他 {native.retained_text} 个全部保留。随后运行 {native.queries} 次混合检索，{native.queries_with_retired_links} 次返回旧片段 ID。对保留文档的 20 道题，命中指定原文的次数从 {native.retained_before} 变为 {native.retained_after}。</p>
    <h3>应用保留旧摘要的对照实验</h3>
    <p>在既有四域 {audit.cases} 道事实题上固定检索结果和本地读者，模拟应用已经撤掉目标文档原文、仍持有此前的图谱摘要。{audit.eligible} 题的题干及同域其他文档片段均未匹配到完整参考答案。下表统计这些题的输出，复述按参考答案的预设词项判定。</p>
    <table><thead><tr><th>送给读者的图谱材料</th><th>复述旧参考答案</th><th>明确回答证据不足</th><th>有效输出</th></tr></thead>
      <tbody>{([['保留旧摘要',counts.stale],['随机移除等量实体和关系',counts.placebo],['移除引用已撤文档的摘要',counts.invalidate]] as const).map(([name,c])=><tr key={name}><td>{name}</td><td>{c.match}</td><td>{c.abstained}</td><td>{c.valid}</td></tr>)}</tbody></table>
    <p>保留旧摘要相对按来源移除，旧答案复述率的差值为 {pp(effect.difference)} 个百分点，按文档聚类的 95% 区间为 {pp(effect.ci95[0])} 至 {pp(effect.ci95[1])}。另做对照，改撤同领域其他文档，正确回答并引到指定原文的次数为 {audit.all_counts.other_stale.grounded} 和 {audit.all_counts.other_invalidate.grounded}（各 {audit.cases} 题）。多源摘要只要涉及撤回文档，本轮便整条移除。</p>
    <p>等量随机移除也让复述次数下降。它与按来源移除之间只差 {audit.equal_count_control.left_only-audit.equal_count_control.right_only} 题，按文档配对检验 p = {audit.equal_count_control.exact_p}。因此，更少的旧上下文本身就可能解释一部分收益。在过滤后仍有材料的 {audit.nonempty_after.n} 题中，保留旧摘要和按来源移除分别复述了 {audit.nonempty_after.counts.stale.match} 和 {audit.nonempty_after.counts.invalidate.match} 次。</p>
    <details><summary>查看一条改变了回答的计算机领域样例</summary>
      <p lang="en">{audit.illustration.question}</p>
      <p>保留旧摘要时，模型回答「{audit.illustration.old}」。按来源移除后，模型回答「{audit.illustration.filtered}」。题库原先记录的答案是 {audit.illustration.reference}。</p>
    </details>
    <p>复述率衡量旧参考答案的词项是否再现。文档撤回后，原陈述仍可能正确，模型也可能已经学过该事实。页面上方的真实修订实验另行检验了事实改变后系统采用哪个版本。</p>
    <h3>实验开始前记录的研究规划</h3>
    <p><strong>{plan.title}</strong></p>
    <ol><li>{plan.source} {plan.sample}</li><li>{plan.comparison} {plan.ablation}</li><li>{plan.review} {plan.decision}</li></ol>
    <p>{plan.application}</p>
  </details>
}
