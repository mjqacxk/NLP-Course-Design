"""Read-only reconciliation of the 320 / 640 rerun, writing only this study's audit."""
from pathlib import Path
from research.verify_comparison_confirmation import audit, read
from research.paired_course_comparison import payload_hash, request_payload, save

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'course_comparison_confirmation'
NEW=OUT.parent/'course_budget_ablation'
# Masked answer labels were scored before joining to the new condition key.
CHANGED={
 ('extension-annotation-corpora','A'):([2,1],'覆盖两种标注，误读月份和词性代码。'),
 ('extension-annotation-corpora','B'):([2,1],'指出斜杠与括号，仍从噪声行虚构个别标记。'),
 ('extension-nnlm-rnn-length','B'):([2,0],'说明两种长度和参数重用，误读输出层和隐层且漏页号。'),
 ('extension-prop-vs-rdf','A'):([2,2],'Cypher 与 SPARQL 均与模型对应并标明来源。'),
 ('extension-classification-targeted','A'):([1,0],'区分输出粒度，却凭空判定整句负面并将电影例子当品牌。'),
 ('extension-triples-vs-vertical','A'):([2,0],'扩写到按谓词分表，但含课件未支持的生日和球队示例。'),
 ('extension-summary-inputs','A'):([1,1],'按输入数量分类正确；把抽取式称作生成式的一种。'),
 ('extension-dense-vs-onehot','A'):([0,0],'仍错选两个示例词为比较对象并混淆稠密与离散表示。'),
 ('extension-beamless-lm-limit','A'):([2,1],'答到历史窗口与梯度问题，但混淆RNN与LSTM，未标出处。'),
 ('extension-beamless-lm-limit','B'):([2,1],'两点均覆盖，引用擅自限定字符，并扩大了复杂度结论。'),
}

def run():
    audit(OLD)
    assert (OLD/'inputs.json').read_bytes()==(NEW/'inputs.json').read_bytes()
    old,new=[read(f/'blind.json') for f in (OLD,NEW)]
    prior={r['id']:r for r in read(OLD/'review.json')['rows']}
    keys=[read(f/'key.json') for f in (OLD,NEW)]
    rows=[]
    for o,n in zip(old,new,strict=True):
        ident=n['id']
        assert all(o[k]==n[k] for k in ('id','question','pages'))
        for label in 'AB':
            arm=keys[1][ident+label]
            prev=next(l for l in 'AB' if keys[0][ident+l]==arm)
            eq=o[prev]==n[label]
            before=prior[ident][prev]
            after,note=(before,'逐字相同，沿用原评。') if eq else CHANGED[ident,label]
            entry=dict(id=ident,arm=arm,identical=eq,old=before,new=after,note=note)
            for limit,folder,answer in [(320,OLD,o[prev]),(640,NEW,n[label])]:
                raw=read(folder/(payload_hash(request_payload(n,arm,limit))+'.json'))
                choice=raw['choices'][0]
                assert choice['message']['content']==answer
                entry[str(limit)]=dict(stop=choice['finish_reason'],tokens=raw['usage']['completion_tokens'])
            rows.append(entry)
    summary={}
    for arm in ('baseline','aligned'):
        subset=[r for r in rows if r['arm']==arm]
        summary[arm]={str(limit):dict(stops=sum(r[str(limit)]['stop']=='length' for r in subset),
                    tokens=sum(r[str(limit)]['tokens'] for r in subset),
                    scores=[sum(r[key][i] for r in subset) for i in (0,1)]) for limit,key in [(320,'old'),(640,'new')]}
    save(OUT/'budget_audit.json',dict(rows=rows,summary=summary))
    print(summary)
if __name__=='__main__':run()
