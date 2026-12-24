import {lazy, Suspense, useState} from 'react'
import bank from '../../research/course_bank_source_review/summary.json'
import budgets from '../../research/course_retrieval_robustness/summary.json'
import heldout from '../../research/course_attribution_extension/summary.json'
import transfer from '../../research/public_evidence_transfer/summary.json'
import generated from '../../research/public_generated_attribution/summary.json'
import domains from '../../research/ultradomain_source_attribution/summary.json'
import paper from '../../research/four_domain_extension/summary.json'
import originalJudge from '../../research/paper_second_judge/summary.json'
import newJudge from '../../research/four_domain_extension/second_judge/summary.json'
import {WithdrawalStudy} from './WithdrawalStudy'
import {VersionedMaterialsStudy} from './VersionedMaterialsStudy'

const pp=(value:number)=>(100*value).toFixed(1)
const range=(values:number[])=>values.map(pp).join(' 至 ')
const domainNames={agriculture:'农业',cs:'计算机',legal:'法律',mix:'混合'}
const count=(votes:Record<string,number>,label:string)=>votes[label]??0
const CourseBankSourceReview=lazy(()=>import('./CourseBankSourceReview').then(m=>({default:m.CourseBankSourceReview})))

export function ResearchEvidenceTransfer(){
  const [showBank,setShowBank]=useState(false)
  const course=budgets['4']
  const split=transfer.split
  const citation=heldout.counts.primary
  const overall=[originalJudge.dimensions.Overall,newJudge.dimensions.Overall]
  const paperTotal=paper.old_n+paper.new_n
  return <section className="panel" aria-labelledby="research-transfer-title">
    <h2 id="research-transfer-title">扩样实验与应用验证</h2>
    <p>课程语义检索已支持分两行编号提问。保持两次检索、四页证据的限制，拆问在 70 道跨讲题中找全两页的次数从 {course.counts.two_orders} 增至 {course.counts.split}。同主题英文双问题上也观察到了提升。</p>
    <VersionedMaterialsStudy/>
    <WithdrawalStudy/>
    <details><summary>检索预算与跨语言验证</summary>
      <table><thead><tr><th>课件页数</th><th>整题一次</th><th>整题换序两次</th><th>分别检索两问</th></tr></thead>
        <tbody>{Object.entries(budgets).map(([k,r])=><tr key={k}><td>{k}</td><td>{r.counts.joint}</td><td>{r.counts.two_orders}</td><td>{r.counts.split}</td></tr>)}</tbody></table>
      <p>课程主对照提高 {pp(course.paired.mean)} 个百分点，按题配对的 95% 区间为 {range(course.paired.ci)} 个百分点。两组查询向量数量相同，编码文本长度有差异。</p>
      <p>SQuAD 1.1 开发集的 {transfer.articles} 篇文章共 {transfer.paragraphs} 段。从同篇不同段各取一问，构成 {split.n} 道双问题，每段最多使用一次。两种策略都在全部段落上用 BM25 检索、都返回四段。分别检索从 {split.hits.two_joint} 提至 {split.hits.split} 道，比对照多 {pp(split.versus_baseline.delta)} 个百分点，按文章重采样的 95% 区间为 {range(split.versus_baseline.ci95)}。对照对两问轮流加倍赋权，再交替合并结果。</p>
    </details>
    <details><summary>实际回答能帮助找到原页吗？</summary>
      <p>补测的 {heldout.questions} 道课程题有 {heldout.fields} 个子答案，指定页与前两批互不重叠。两个 AI 评阅者分别盲审正文，在 {heldout.agreement} 个子项上意见相同，κ = {heldout.kappa.toFixed(2)}。</p>
      <table><thead><tr><th>课程引用方法</th><th>答对且引对</th><th>引错页</th><th>答错仍给引用</th></tr></thead><tbody>
        {([['模型原引',citation.model],['按问题匹配',citation.question_only],['核对答案新增词',citation.answer_anchor]] as const).map(([name,r])=><tr key={name}><td>{name}</td><td>{r.strict}</td><td>{r.wrong_page}</td><td>{r.incorrect_answer_cited}</td></tr>)}</tbody></table>
      <p>按主评判分，核对答案新增词相对原引改善 {heldout.paired.primary.benefit} 题、退步 {heldout.paired.primary.harm} 题，按整题交换策略的双侧精确检验 p = {heldout.paired.primary.p}。补测支持继续研究引用定位，自动替换引用仍有错引风险。</p>
      <p>英文实测另外从 24 篇文章各取 4 题，将四个候选段落打乱，用本地 Qwen3-4B 作答。同一批 {generated.n} 题中，按问题定位首段命中 {generated.hits.question} 次，加入模型答案后为 {generated.hits.generated} 次，加入人工标准答案为 {generated.hits.known_answer} 次。模型答案条件的 95% 差值区间为 {range(generated.versus_baseline.ci95)} 个百分点。答案本身精确匹配 {generated.exact_match} 题。</p>
    </details>
    <details><summary>已有参考答案时，能否核对出处？</summary>
      <p>SQuAD 去重后共 {transfer.source.n.toLocaleString('en-US')} 题。固定问题检索所得四段，用问题排序时有 {transfer.source.hits.question} 题首段命中。加入已知标准答案后为 {transfer.source.hits.known_answer}，换入同篇另一段的答案后为 {transfer.source.hits.wrong_answer}。这些题与双问题和本地读者抽样有重叠。</p>
      <p>把同一规则用于 UltraDomain 长文档，排除同问对应多个指定来源的 {domains.raw-domains.n} 条记录，保留 {domains.n} 题。各列是首位命中指定文档的题数。</p>
      <table><thead><tr><th>领域</th><th>题数</th><th>仅问题</th><th>加参考答案</th><th>换入其他答案</th></tr></thead>
        <tbody>{(Object.keys(domainNames) as (keyof typeof domainNames)[]).map(k=>{const r=domains.per_domain[k];return <tr key={k}><td>{domainNames[k]}</td><td>{r.n}</td><td>{r.hits.question}</td><td>{r.hits.known_answer}</td><td>{r.hits.wrong_answer}</td></tr>})}</tbody></table>
      <p>法律领域贡献了 {domains.per_domain.legal.hits.known_answer-domains.per_domain.legal.hits.question} 个净增命中，其他三个领域按来源文档重采样的差值区间均触及零。这项任务适合给已有答案的题库校对来源。<a href="https://rajpurkar.github.io/SQuAD-explorer/" target="_blank" rel="noreferrer">SQuAD 数据说明</a> · <a href="https://huggingface.co/datasets/TommyChien/UltraDomain" target="_blank" rel="noreferrer">UltraDomain 数据说明</a></p>
    </details>
    <details onToggle={event=>setShowBank(event.currentTarget.open)}><summary>课程题库原页核对 · {bank.n} 道题</summary>
      <p>在原有跨讲题的 {bank.n} 个子问题上，用 BGE-M3 选出四页，再用题库参考答案辅助定位。首选命中指定页从 {bank.hits.dense} 次升至 {bank.hits.known_answer} 次，改用同讲另一道题的答案则为 {bank.hits.wrong_answer} 次。按讲次重采样的 95% 差值区间为 {range(bank.versus_dense.ci95)} 个百分点。下列记录供逐页校对，题库保留原有标注。</p>
      {showBank&&<Suspense fallback={<p>正在读取题目和页码…</p>}><CourseBankSourceReview/></Suspense>}
    </details>
    <details><summary>LightRAG 原实现的四域扩样与换序盲评</summary>
      <p>复用相同的四域索引、局部语料和生成设置，新增 {paper.new_n} 道解释与比较题，合计 {paperTotal} 题。每题由官方 naive 和 hybrid 检索、同一本地模型生成两份回答。两位本地 Qwen 评委分别交换呈现顺序，评价综合偏好。</p>
      <table><thead><tr><th>题组与评委</th><th>朴素检索胜</th><th>LightRAG 胜</th><th>平局</th><th>换序变化</th><th>无有效判定</th></tr></thead>
        <tbody>{overall.flatMap((group,i)=>(['original','second'] as const).map((judge,j)=><tr key={i+'-'+judge}><td>{i?'新增':'原有'} {i?paper.new_n:paper.old_n} 题 · {j?'Qwen2.5':'Qwen3'}</td>{['naive','lightrag','tie','order_sensitive','invalid'].map(label=><td key={label}>{count(group[judge],label)}</td>)}</tr>))}</tbody></table>
      <p>两位评委都在正反两种顺序下选中朴素检索的有 {overall.reduce((n,r)=>n+count(r.cross,'naive / naive'),0)} 题，均选中 LightRAG 的有 {overall.reduce((n,r)=>n+count(r.cross,'lightrag / lightrag'),0)} 题。两位评委属于同一模型家族，分数反映这批本地回答的偏好。</p>
    </details>
  </section>
}
