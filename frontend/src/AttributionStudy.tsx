import summary from '../../research/course_answer_attribution/summary.json'
import replay from '../../research/course_answer_attribution/replay.json'
import examples from '../../research/course_answer_attribution/examples.json'

const methods={model:'模型原引',question_only:'按问题匹配课件',answer_anchor:'核对答案中的新增词'}
const lecture=(page:string)=>{const [n,p]=page.split(',');return '第 '+n+' 讲 · PDF 第 '+p+' 页'}

export function AttributionStudy(){
  return <details className="panel"><summary>回答生成后，如何定位引用原页？</summary>
    <p>从前次拆问试验剩余的 58 题中固定随机抽取 {summary.n} 题。每题使用拆问检索返回的四页，生成一次本地回答。三种方法共享答案和片段，只调整引用页号。</p>
    <p>候选方法比较子问题、回答和各页词项。回答中新增的词在某一页更集中、且与次优页拉开预定差距时，选取该页。回答重复题目或明确表示证据不足时，放弃自动归引。</p>
    <table><thead><tr><th>引用策略</th><th>有引用</th><th>引到指定页</th><th>答对且引对</th><th>错误答案仍有引用</th></tr></thead><tbody>
      {(Object.keys(methods) as (keyof typeof methods)[]).map(m=><tr key={m}><td>{methods[m]}</td><td>{summary.counts[m].with_citation}</td><td>{summary.counts[m].right_page}</td><td>{summary.counts[m].strict}</td><td>{summary.counts[m].incorrect_answer_cited}</td></tr>)}
    </tbody></table><p>分母均为 {summary.n*2} 个子答案。单一 AI 评阅者只依据问题、课件参考答案和去除引用的正文判分；程序另行核对指定页。按每题两个子项的严格通过数比较，候选方法相对模型原引有 {summary.wins} 胜、{summary.ties} 平、{summary.losses} 负。</p>
    <p>每题两个子答案作为一组交换方法标签，双侧精确检验 p = {summary.paired_p.toFixed(4)}。正确性由一名 AI 评阅者判定；指定页是题库记录的参考页，其他页也可能支持同一陈述。</p>
    <p>保持规则和阈值不变，在上轮 {replay.n} 道不同题的留存回答上回放，答对且引对从 {replay.counts.model.strict}/24 变为 {replay.counts.answer_anchor.strict}/24。主试验中发生过一次错误补引：LSTM 单元数答错，候选页讨论相同模型，却是另一段代码。引用定位无法独立判定句子正确。</p>
    <details><summary>查看发生变化的引用（{examples.length} 项）</summary>{examples.map((e,i)=><details key={i}><summary>{e.question}</summary><p>{e.answer}</p><p>正文评分：{e.correct?'正确':'未通过'} · 指定依据：{lecture(e.designated)}</p><p>原引：{e.before.map(n=>'P'+n).join('、')||'无'} · 候选：{e.after.map(n=>'P'+n).join('、')||'无'}</p>{e.passages.map((text,j)=><details key={j}><summary>P{j+1} · {lecture(e.pages[j])}</summary><p>{text}</p></details>)}</details>)}</details>
  </details>
}
