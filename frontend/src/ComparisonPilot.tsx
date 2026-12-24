import review from '../../research/paired_course_comparison/review.json'
import assignment from '../../research/paired_course_comparison/key.json'
import cases from '../../research/paired_course_comparison/blind.json'
import repeatReview from '../../research/course_comparison_confirmation/review.json'
import repeatAssignment from '../../research/course_comparison_confirmation/key.json'
import repeatCases from '../../research/course_comparison_confirmation/blind.json'

import budgetReview from '../../research/course_budget_ablation/review.json'
import budgetKeys from '../../research/course_budget_ablation/key.json'
import budgetCases from '../../research/course_budget_ablation/blind.json'
import budgetSummary from '../../research/course_budget_ablation/summary.json'

type Label='A'|'B'
type Item={id:string;question:string;pages:Record<string,string|undefined>;A:string;B:string}
type Rating={id:string;A:number[];B:number[];note:string}

function PairedResults({title,items,ratings,keys}:{title:string;items:Item[];ratings:Rating[];keys:Record<string,string>}){
  const rows=ratings.map(r=>{
    const aligned:Label=keys[r.id+'A']==='aligned'?'A':'B'
    const base:Label=aligned==='A'?'B':'A'
    const diff=r[aligned].reduce((sum,v,i)=>sum+v-r[base][i],0)
    return {...r,aligned,base,diff,item:items.find(c=>c.id===r.id)!}
  })
  return <section><h3>{title}</h3>
    <p>{rows.length} 题中 {rows.filter(r=>r.diff>0).length} 胜、{rows.filter(r=>r.diff===0).length} 平、{rows.filter(r=>r.diff<0).length} 负（显式比较提示相对基础提示）。</p>
    <table><thead><tr><th>提示</th><th>完整性</th><th>证据支持</th></tr></thead><tbody>{(['base','aligned'] as const).map(k=><tr key={k}><td>{k==='base'?'基础提示':'显式比较'}</td>{[0,1].map(i=><td key={i}>{rows.reduce((sum,r)=>sum+r[r[k]][i],0)} / {2*rows.length}</td>)}</tr>)}</tbody></table>
    {rows.map(r=><details key={r.id}><summary>{r.item.question}</summary><p>{r.note}</p>{(['A','B'] as const).map(label=><section key={label}><h4>{label===r.aligned?'显式比较对象':'基础提示'} · 完整性 {r[label][0]}/2 · 依据 {r[label][1]}/2</h4><p style={{whiteSpace:'pre-wrap'}}>{r.item[label]}</p></section>)}<details><summary>核对本题输入课件</summary>{Object.entries(r.item.pages).map(([id,page])=><p key={id}>{id} · {page}</p>)}</details></details>)}
  </section>
}

function BudgetAblation(){
  return <details><summary>输出上限实验 · 320 与 640 token</summary>
    <p>对同一批 {budgetSummary.questions} 道题重跑两种提示，保持课件、模型、温度和种子一致。表中两项评分各满分 {budgetSummary.questions*2}。输出 token 为整组实际消耗。</p>
    <table><thead><tr><th>提示</th><th>上限</th><th>触顶数</th><th>完整性</th><th>证据支持</th><th>输出 token</th></tr></thead><tbody>
      {(['baseline','aligned'] as const).flatMap(arm=>budgetSummary.arms[arm].budgets.map(r=><tr key={arm+r.limit}><td>{arm==='aligned'?'显式比较':'基础提示'}</td><td>{r.limit}</td><td>{r.length_stops}</td><td>{r.completeness}</td><td>{r.support}</td><td>{r.total_tokens}</td></tr>))}
    </tbody></table>
    <p>两次运行中，基础提示有 {budgetSummary.arms.baseline.identical} 份输出完全相同，显式比较有 {budgetSummary.arms.aligned.identical} 份完全相同。原先触顶的显式比较回答中，仅 {budgetSummary.arms.aligned.prefix_extensions} 份在重跑时完整保留旧文本并接着生成。相同回答沿用原分，发生变化的回答依相同量表复核。</p>
    <PairedResults title="640 token 逐题结果" items={budgetCases} ratings={budgetReview.rows} keys={budgetKeys}/>
  </details>
}

export function ComparisonPilot(){
  return <details className="panel"><summary>中文比较题 · 固定课件依据对照实验</summary>
    <p>本地 Qwen2.5-3B 对每道题使用相同课件片段、解码参数和 320 个输出 token 上限，两组提示只相差一句“先辨认问题中比较的两个对象，分别解释每个对象，再概括区别”。A/B 顺序随机，判分后揭盲。</p>
    <p>{review.rubric}</p>
    <PairedResults title="先导试验" items={cases} ratings={review.rows} keys={assignment}/>
    <PairedResults title="冻结提示后的确认试验" items={repeatCases} ratings={repeatReview.rows} keys={repeatAssignment}/>
    <BudgetAblation/>
    <p>确认组从同一课程另取 12 道比较题并重新提问，与先导组题目 ID 无重合。生成前冻结问题与课件。本次仅评价给定证据后的回答，评分来自一名 AI 评阅者。</p>
    <p>确认组 12 题中，显式比较提示有 7 次触及 320 token 上限，基础提示有 1 次。模型曾把独热编码与稠密向量的比较误读为两个示例词的比较，也因扩写单表例子耗尽预算。课程问答保留按问题选择证据、逐段标注来源的流程；这组实验支持继续检验按题型分配回答篇幅的做法。</p>
  </details>
}
