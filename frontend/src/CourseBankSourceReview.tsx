import {useState} from 'react'
import review from '../../research/course_bank_source_review/review.json'

const links:Record<string,string>=review.pages
const categories={changed:'首选页发生变化',outside:'四页均未包含指定页',all:'全部题目'}
type Category=keyof typeof categories

function PageLink({page}:{page:string}){
  const [chapter,n]=page.split(',')
  return <a href={links[page]} target="_blank" rel="noreferrer">第 {chapter} 讲 · PDF 第 {n} 页</a>
}

export function CourseBankSourceReview(){
  const [category,setCategory]=useState<Category>('changed')
  const [selected,setSelected]=useState('')
  const items=review.rows.filter(r=>category==='all'||(category==='changed'?r.choices.known_answer!==r.choices.dense:!r.candidates.includes(r.gold)))
  const row=items.find(r=>r.id===selected)??items[0]
  return <div className="bank-source-review">
    <label>查看范围 <select value={category} onChange={e=>{setCategory(e.target.value as Category);setSelected('')}}>
      {(Object.keys(categories) as Category[]).map(k=><option key={k} value={k}>{categories[k]}</option>)}
    </select></label>
    {row?<><label>选择题目（{items.length} 道） <select value={row.id} onChange={e=>setSelected(e.target.value)}>
      {items.map(r=><option key={r.id} value={r.id}>{r.question}</option>)}
    </select></label><h4>{row.question}</h4><p>题库参考答案为「{row.reference}」。</p>
      <table><thead><tr><th>来源</th><th>打开课件原页</th></tr></thead><tbody>
        <tr><td>题库记录</td><td><PageLink page={row.gold}/></td></tr>
        <tr><td>问题检索首选</td><td><PageLink page={row.choices.dense}/></td></tr>
        <tr><td>{row.suggested?'参考答案辅助首选':'保留检索首选'}</td><td><PageLink page={row.choices.known_answer}/></td></tr>
      </tbody></table>
    </>:<p>这个范围内没有题目。</p>}
  </div>
}
