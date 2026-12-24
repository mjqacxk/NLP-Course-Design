import {useId, useState} from 'react'
import {Check, Pencil} from 'lucide-react'

export function EditableText({label,value,onChange,disabled,multiline=false}:{
  label:string; value:string; onChange:(value:string)=>void; disabled:boolean; multiline?:boolean
}) {
  const [editing,setEditing]=useState(false)
  const id=useId()
  return <section className={'readable-field '+(multiline?'long-field':'')}>
    <div className="readable-field-heading"><label htmlFor={editing?id:undefined}>{label}</label>
      <button disabled={disabled} aria-label={(editing?'完成编辑':'编辑')+label} onClick={()=>setEditing(value=>!value)}>
        {editing?<Check size={14}/>:<Pencil size={14}/>} {editing?'完成编辑':'编辑'}
      </button>
    </div>
    {editing?<textarea id={id} autoFocus value={value} aria-label={label} rows={multiline?8:4}
      disabled={disabled} onChange={event=>onChange(event.target.value)} onKeyDown={event=>{if(event.key==='Escape')setEditing(false)}}
    />:<div className="readable-field-content">{value||'尚未填写，可点击编辑补充。'}</div>}
  </section>
}
