import {useState} from 'react'
import study from '../../research/versioned_materials/summary.json'
import mask from '../../research/versioned_materials/mask_control.json'
import native from '../../research/versioned_materials/native.json'
import guard from '../../research/versioned_materials/guard_summary.json'
import parserReplay from '../../research/versioned_materials/guard_parser_replay.json'

const points=(fraction:number)=>(100*fraction).toFixed(1)
const interval=(ci:number[])=>ci.map(points).join(' 至 ')
const reasons: Record<string,string>={
  correct:'回答和出处均通过', invalid_format:'回答格式无效', answer_on_removed:'依据消失后仍然作答',
  gold_not_retrieved:'前四段未找全指定原文', wrong_value_or_missing:'找到了原文，答案仍有错误或遗漏',
  wrong_citation:'答案正确，引用未命中指定原文',
}
const types: Record<string,string>={changed:'事实改变',stable:'事实未变',removed:'依据消失',two_sources:'需要两处依据'}
const experiments=[
  ['事实改变 · 答对新值',study.groups.changed,'answer'],
  ['事实改变 · 答对且引到新版',study.groups.changed,'strict'],
  ['事实未变 · 原文支持答案',study.groups.stable,'grounded'],
  ['依据消失 · 正确留空',study.groups.removed,'strict'],
  ['需要两处依据 · 两项都答对且引对',study.groups.two_sources,'strict'],
] as const

export function VersionedMaterialsStudy(){
  const [selected, setSelected]=useState(study.examples.findIndex(e=>e.id==='scikit-learn/change1'))
  const sample=study.examples[selected]??study.examples[0]
  const changed=study.groups.changed.effects
  const stable=study.groups.stable.effects.grounded
  return <details className="revision-study"><summary>真实版本修订实验 · 材料变了，答案会跟着变吗？</summary>
    <p>LightRAG 原论文在表 5 比较新增文档的索引开销。课程里的另一种情况是老师修订了同一份讲义。旧版和新版对同一问题给出不同答案时，系统能否找到新值，并让学生点回支持它的原文？ <a href="https://aclanthology.org/2025.findings-emnlp.568/" target="_blank" rel="noreferrer">原论文与实验设置</a></p>
    <p>用机器学习、科学计算和开发工具三个主题的 {study.families} 个公开软件项目做对照。每个项目选两个有发布日期的版本，保留安装声明和随版本发布的使用指南。先封存题目、标准答案和对应原句，再让本地 Qwen3-4B 回答 {study.questions} 道题。每题指明项目，检索限定在该项目内，最多交给模型四段原文。</p>
    <h3>沿用旧检索结果，会损失哪些答案？</h3>
    <table><thead><tr><th scope="col">评判条件</th><th scope="col">旧缓存</th><th scope="col">按来源更新</th><th scope="col">全量重建</th></tr></thead>
      <tbody>{experiments.map(([label,group,key])=><tr key={label}><th scope="row">{label}</th>
        {(['stale','incremental','rebuild'] as const).map(arm=><td key={arm}>{group.counts[arm][key]} / {group.n}</td>)}</tr>)}</tbody></table>
    <p>对已改变的事实，单看新值回答，按来源更新比沿用旧缓存高 {points(changed.answer.mean)} 个百分点（按来源家族、分主题重采样的 95% 区间 {interval(changed.answer.ci95)}）。同时要求引到新版本时，差值为 {points(changed.strict.mean)} 个百分点；旧缓存中只有旧版原文。</p>
    <p>未变事实允许引用所见版本中支持同一结论的原句。更新前后有 {stable.improved} 题改善，{stable.worsened} 题退步，差值区间为 {interval(stable.ci95)} 个百分点。每个项目仅一题，结果对个别项目较敏感。</p>
    <p>预设的两个判据是新事实主指标差值区间下限大于零、未变事实有据正确率差值区间下限高于 −5 个百分点。本轮{study.changed_ci_pass&&study.stable_ci_pass?'达到两项样本内判据':'未同时达到这两项判据'}。依据消失题检验特定条件下是否仍明示最低版本，其他条件可以继续有声明。</p>
    <h3>核对一道原题</h3>
    <label>选择案例 <select value={sample.id} onChange={e=>setSelected(study.examples.findIndex(s=>s.id===e.target.value))}>
      {study.examples.map(s=><option key={s.id} value={s.id}>{s.id.split('/')[0]} · {types[s.kind]} · {reasons[s.reason]}</option>)}
    </select></label>
    <p lang="en">{sample.question}</p>
    <p>旧版标准值 {sample.old_values.join(' / ')}，新版标准值 {sample.current_values.join(' / ')||'无明示依据，应留空'}。</p>
    {(['stale','incremental'] as const).map(arm=><div key={arm}><strong>{arm==='stale'?'沿用旧缓存':'按来源更新'}</strong>
      {sample.outputs[arm]?.length?<ul>{sample.outputs[arm]?.map((part,i)=><li key={i}><span>{part.value}（引用版本 {part.version}）</span>
        <div lang="en">{part.quote}</div></li>)}</ul>:<p>{sample.outputs[arm]===null?'格式无效':'模型未给出值'}</p>}</div>)}
    <p><a href={sample.urls.old} target="_blank" rel="noreferrer">查看 {sample.versions[0]} 原始发布页</a> · <a href={sample.urls.new} target="_blank" rel="noreferrer">查看 {sample.versions[1]} 原始发布页</a></p>
    <h3>更新索引的成本</h3>
    <p>每次只替换一个项目，检查全库正文、版本绑定和检索顺序。两种更新方式在 {study.ranking_equal} / {study.questions} 题上返回相同的证据顺序，因此共享同一次模型输出。{study.observations} 个实验条件观测对应 {study.requests} 个不同的模型输入。每次更新重复计时 {study.timing.replicates} 次，按项目取中位数后，内存 SQLite 全文索引的局部更新时间中位数为 {study.timing.incremental_ms.toFixed(1)} 毫秒，全量重建为 {study.timing.rebuild_ms.toFixed(1)} 毫秒。计时覆盖索引操作，问答和模型建图另计。</p>
    <h3>在官方 LightRAG 上重放版本替换</h3>
    <p>从三个主题各取一个项目，每个版本保留两段，依次建旧图、调用官方删除接口并插入新版，以及另建全新图。重新打开 LightRAG {native.version} 后，对同一组 {native.arms.incremental.queries} 题执行混合检索。局部更新后有 {native.arms.incremental.nonempty} 题返回证据，{native.arms.incremental.with_old_references} 题返回旧片段或指向旧片段的图谱来源。局部更新与独立重建的原文片段顺序在 {native.same_chunk_order} 题上一致，图谱来源集合在 {native.same_graph_sources} 题上一致。</p>
    <p>逐条追溯发现，有 {study.native_graph_differences.filter(d=>d.all_from_other_current_projects).length} 题的来源差异全部来自其他项目的当前版本。这给后续实验留下了更具体的问题：跨项目的图谱来源进入上下文，会帮助回答，还是引入无关内容？</p>
    <h3>按来源删除摘要，比随机删除更有效吗？</h3>
    <p>在此前四域实验的 {mask.all.n} 道题上，同时匹配删除的实体数、关系数、文本 token 数与最终提示长度。按来源删除后有 {mask.all.totals[0]} 题复述旧答案，三个固定随机种子分别有 {mask.all.totals.slice(1).join('、')} 题。随机删除相对按来源删除的平均差为 {points(mask.all.random_minus_target.mean)} 个百分点（按文档聚类的 95% 区间 {interval(mask.all.random_minus_target.ci95)}）。其中 {mask.informative.n} 题可选两种以上符合条件的删除组合。</p>
    <h3>对课程问答的启示</h3>
    <p>主实验有 {study.groups.removed.n-study.groups.removed.counts.incremental.strict} 道题在指定条件的声明消失后仍给出数值。为此增加了一道引用核验：逐项比对模型所引原句中的依赖名称、适用条件、比较符号和数值。四项一致才保留回答；原文未支持任何候选值时留空。核验只读取模型实际引用的材料。</p>
    <p>另外选取与主实验无重叠的 {guard.families} 个项目，事先固定 {guard.heldout_questions} 道题。在 {guard.heldout.absent.n} 道指定条件下没有最低版本依据的题中，正确留空由 {guard.heldout.absent.baseline} 道变为 {guard.heldout.absent.checked} 道；在 {guard.heldout.positive.n} 道有明确依据的题中，答对且引对由 {guard.heldout.positive.baseline} 道变为 {guard.heldout.positive.checked} 道。这项核验适用于格式明确的版本声明，抽象概念解释和跨页推理需要另外验证。</p>
    <p>初版核验误删了 numba 文档里正确的开发版号 0.44.0dev0。改用标准版本解析器后，用同一批模型输出回放，有据题答对且引对 {parserReplay.groups.positive.strict} / {parserReplay.groups.positive.n}，无据题正确留空 {parserReplay.groups.absent.strict} / {parserReplay.groups.absent.n}。这次修复发生在查看独立测试结果之后，单独记录。</p>
    <p>原句改写、原句删除和原句移到新版本，需要分别检验。正式切换课程问答前，应再用教师发布的真实修订课件检验旧引用、未变知识和跨页回答。本次材料按是否含有可核对的变化选入，自动按封存值和原文评分，适用范围是这批英文技术文档与本地读者。</p>
  </details>
}
