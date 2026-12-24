import {useState, type ReactNode} from 'react'
import {Check, Circle, Copy, AlertCircle, CheckCircle2} from 'lucide-react'

type Tone = 'neutral' | 'info' | 'success' | 'warning' | 'danger'

export function StatusBadge({children, tone='neutral'}:{children:ReactNode; tone?:Tone}) {
  const Icon = tone === 'success' ? CheckCircle2 : tone === 'warning' || tone === 'danger' ? AlertCircle : Circle
  return <span className={'ui-badge tone-'+tone}><Icon size={13}/>{children}</span>
}

export function VersionBadge({value, label='版本'}:{value?:string|null; label?:string}) {
  const [copied,setCopied] = useState(false)
  const [error,setError] = useState(false)
  async function copy() {
    try {
      await navigator.clipboard.writeText(value || '')
      setCopied(true)
      setError(false)
    } catch {
      setError(true)
    }
  }
  return <span className="ui-version">
    <span>{label}</span>
    {value ? <><code title={value}>{value.slice(0,12)}</code><button aria-label={'复制完整'+label} title={value}
      onClick={()=>void copy()}>{copied?<Check size={13}/>:<Copy size={13}/>}</button></> : <span>未记录</span>}
    <span className="sr-only" role="status">{error?'复制失败，可在版本详情中选择全文':copied?'已复制完整'+label:''}</span>
  </span>
}

export function MetricCard({label,value,unit,detail,icon,children}:{
  label:string; value:number|null; unit?:string; detail?:string; icon?:ReactNode; children?:ReactNode
}) {
  return <article className="ui-metric">
    <div className="ui-metric-label"><span>{label}</span>{icon}</div>
    <strong>{value === null ? '—' : value.toLocaleString()}<small>{unit}</small></strong>
    {detail&&<p>{detail}</p>}{children}
  </article>
}

export function PageHeader({eyebrow,title,description,actions}:{
  eyebrow:string; title:string; description:string; actions?:ReactNode
}) {
  return <header className="workspace-heading"><div><span className="eyebrow">{eyebrow}</span>
    <h1>{title}</h1><p>{description}</p></div>{actions&&<div className="workspace-heading-actions">{actions}</div>}</header>
}

export function EmptyState({title,description,children}:{title:string;description:string;children?:ReactNode}) {
  return <div className="ui-empty"><span className="ui-empty-mark"><Circle size={26}/></span>
    <strong>{title}</strong><p>{description}</p>{children}</div>
}
