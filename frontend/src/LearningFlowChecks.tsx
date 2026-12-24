import practice from '../../research/practice_paraphrase_scores.json'
import before from '../../research/ui_performance/course-before.json'
import after from '../../research/ui_performance/course-after.json'

export function LearningFlowChecks(){
  const score=(offset:number,method:'old'|'current')=>practice.rows.filter(r=>r.offset===offset&&r[method]===r.id).length
  return <details className="panel"><summary>学习流程验证 · 练习匹配与图谱性能</summary>
    <h3>中文改写能否找到同一道练习？</h3>
    <p>从 {practice.bankSize} 道题中取首选结果。固定 12 个改写问题，每题分别提供目标原页、以及页码加一的模拟引用，比较原有匹配与新版匹配。</p>
    <table><thead><tr><th>引用条件</th><th>原版命中</th><th>新版命中</th></tr></thead><tbody>{[0,1].map(offset=><tr key={offset}><td>{offset?'页码偏移一页':'目标原页'}</td><td>{score(offset,'old')} / 12</td><td>{score(offset,'current')} / 12</td></tr>)}</tbody></table>
    <details><summary>逐题核对匹配结果</summary>{practice.rows.filter(r=>r.offset===1).map(r=><p key={r.id}>{r.query}<br/>目标题 {r.id} · 首选 {r.current||'无匹配'}</p>)}</details>
    <h3>全概念视图的实机交互</h3>
    <p>Edge {after.browser}，{after.viewport.join(' × ')}，{after.nodes} 个节点、{after.edges} 条边。已加载的问答与图谱往返切换 6 次，图谱连续拖动 4 轮。一次同机前后对照，结果受机器负载和浏览器调度影响。</p>
    <table><thead><tr><th>指标</th><th>优化前</th><th>优化后</th></tr></thead><tbody>{([
      ['切页中位数',before.medianSwitchMs,after.medianSwitchMs],
      ['重绘间隔中位数',before.medianPaintIntervalMs,after.medianPaintIntervalMs],
      ['重绘间隔 P95',before.p95PaintIntervalMs,after.p95PaintIntervalMs],
    ] as const).map(([label,a,b])=><tr key={label}><td>{label}</td><td>{a.toFixed(1)} ms</td><td>{b.toFixed(1)} ms</td></tr>)}</tbody></table>
  </details>
}
