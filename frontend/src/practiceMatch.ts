type PageRef={document_id:string;page_start:number}
type Candidate={id:string;question:string;answer:string;sources:Record<string,PageRef>}

function features(text:string){
  const tokens=new Set<string>()
  for(const term of text.normalize('NFKC').toLowerCase().match(/[a-z0-9]+(?:-[a-z0-9]+)*|[\p{Script=Han}]+|[πθ]/gu)||[]){
    if(!/^\p{Script=Han}/u.test(term)||term.length===1){tokens.add(term);continue}
    for(let i=0;i<term.length-1;i++)tokens.add(term.slice(i,i+2))
  }
  return tokens
}

export function practiceIndex<T extends Candidate>(questions:T[]){
  const entries=questions.filter(q=>q.answer).map(q=>({q,terms:features(q.question),refs:Object.values(q.sources)}))
  const frequency=new Map<string,number>()
  for(const entry of entries)for(const t of entry.terms)frequency.set(t,(frequency.get(t)||0)+1)
  return function match(question:string,pages:PageRef[]){
    const terms=features(question)
    let best:T|undefined, bestScore=0
    for(const {q,terms:target,refs} of entries){
      if(q.question===question)continue
      const same=refs.some(r=>pages.some(p=>p.document_id===r.document_id))
      if(!same)continue
      const hit=refs.some(r=>pages.some(p=>p.document_id===r.document_id&&p.page_start===r.page_start))
      let relevance=0
      for(const t of terms){
        if(target.has(t))relevance+=Math.log((entries.length+1)/((frequency.get(t)||0)+1))
      }
      if(!hit&&relevance<5)continue
      const score=relevance/Math.sqrt(Math.max(1,target.size))+(hit?3:0)
      if(score>bestScore){bestScore=score;best=q}
    }
    return best
  }
}
