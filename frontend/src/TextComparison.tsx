export function TextComparison({original,revised}:{original:string;revised:string}) {
  const before=Array.from(original), after=Array.from(revised)
  let start=0, end=0
  while(start<Math.min(before.length,after.length)&&before[start]===after[start]) start++
  while(end<Math.min(before.length,after.length)-start&&before[before.length-1-end]===after[after.length-1-end]) end++
  const changed=original!==revised
  const preview=(chars:string[],kind:'removed'|'added')=><pre>{chars.slice(0,start).join('')}<mark className={kind}>{chars.slice(start,chars.length-end).join('')}</mark>{end?chars.slice(-end).join(''):''}</pre>
  return <details className="text-comparison"><summary>查看文字差异 · {changed?'有修改':'与原文一致'}</summary>
    <p>高亮从首处改动到末处改动的范围，包含范围内未变动的文字。</p>
    <div><section><h3>原始 OCR A</h3>{preview(before,'removed')}</section><section><h3>修订草稿 B</h3>{preview(after,'added')}</section></div>
  </details>
}
