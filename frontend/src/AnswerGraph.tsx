import {useState} from 'react'
type Concept={id:string;label:string;aliases:string[]}
let catalog:Promise<Concept[]>|undefined
export function AnswerGraph({question,answer,onSelect}:{question:string;answer:string;onSelect:(id:string)=>void}){
  const [items,setItems]=useState<Concept[]>([]),[note,setNote]=useState('')
  async function find(){
    try{
      catalog??=fetch('/api/course-graph/concepts').then(async r=>{if(!r.ok)throw Error();return await r.json() as Concept[]}).catch(e=>{catalog=undefined;throw e})
      const q=question.toLowerCase(), a=answer.toLowerCase()
      const ranked=(await catalog).map(node=>{
        const names=[node.label,...node.aliases].map(n=>n.toLowerCase()).filter(n=>n.length>=2)
        const score=Math.max(0,...names.map(n=>q.includes(n)?200+n.length:a.includes(n)?n.length:0))
        return {node,score}
      }).filter(n=>n.score>0).sort((a,b)=>b.score-a.score)
      setItems(ranked.slice(0,5).map(n=>n.node));setNote(ranked.length?'':'这条回答暂无对应图谱节点。')
    }catch{setNote('图谱读取失败，可重试。')}
  }
  return <><button className="copy-button" onClick={()=>items.length?setItems([]):void find()}>查看概念关系</button>{items.map(n=><button className="inline-source" key={n.id} onClick={()=>onSelect(n.id)}>{n.label} ↗</button>)}<small role="status">{note}</small></>
}
