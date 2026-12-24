"""Freeze revision questions against literal passages in publisher-provided release guides."""
import re
from collections import Counter
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from research.revision_sources import OUT, WORK, guide, candidates, dependency_facts, read, write_json, content_hash, sha256
from research.reproduction_io import now

# The anchor identifies a paragraph in each original guide, independently of retrieval order.
GUIDES={
 'scikit-learn':('Who started the project in 2007?','David Cournapeau','started in 2007 by David Cournapeau'),
 'transformers':('Which lowercase high-level function does the quick example import directly from transformers?','pipeline','from transformers import pipeline'),
 'spacy':('Along with syntax, what acronym names the task supported by the built-in visualizers?','NER','visualizers** for syntax and NER'),
 'librosa':('Which URL does the guide give for its complete reference manual and introductory tutorials?','https://librosa.org/doc/','for a complete reference manual'),
 'optuna':('What hyphenated phrase describes the imperative style of the user API?','define-by-run','define-by-run* style user API'),
 'datasets':('Which conda channel is listed first, before conda-forge, in the installation example?','huggingface','conda install -c huggingface -c conda-forge datasets'),
 'accelerate':('Which launcher symbol does the notebook example import from accelerate?','notebook_launcher','from accelerate import notebook_launcher'),
 'torchmetrics':('What pip extra does the guide show for audio metrics?','audio','pip install torchmetrics[audio]'),
 'pandas':('Which missing-data marker spelled with a lowercase a is listed for missing values?','NaN',('represented as NaN','`NaN`, `NA`, or `NaT`')),
 'xarray':('What was the former project name?','xray','**xray**'),
 'dask':('Which programming approach does the opening description say this analytics library provides?','parallel computing','flexible parallel computing library'),
 'astropy':('Which scientific field is the community developing a single core Python package for?','astronomy','single core package for astronomy in Python'),
 'scikit-image':('In which journal was the 2014 article about Image processing in Python published?','PeerJ','PeerJ 2:e453'),
 'bokeh':('What exact conda command is shown to install the library in the installation section?','conda install bokeh','conda install bokeh'),
 'seaborn':('Which plotting library does the guide use for figure styling or as its visualization foundation?','matplotlib',('control over matplotlib figure styling','based on matplotlib')),
 'geopandas':('Which geometry library does the overview pair with pandas?','shapely','capabilities of `pandas`_ and `shapely`_'),
 'sphinx':('What markup language does the project guide identify for source text?','reStructuredText','uses reStructuredText as its markup language'),
 'pytest':('Which plain Python statement is used with detailed assertion introspection?','assert','only plain ``assert`` statements'),
 'ipython':('For which notebook ecosystem does the guide list a Python kernel?','Jupyter','kernel to work with Python code in Jupyter'),
 'black':('Which style checker does the overview mention when describing freedom from hand-formatting?','pycodestyle','freedom from `pycodestyle`'),
 'virtualenv':('What adjective does the guide use for the virtual Python environments that the tool creates?','isolated','creating isolated `virtual` python environments'),
 'poetry':('Which single project file replaces setup.py and requirements.txt according to the overview?','pyproject.toml',('uses `pyproject.toml` to replace','with a simple `pyproject.toml`')),
 'nbconvert':('Which output format is requested in the command-line example for mynotebook.ipynb?','html','jupyter nbconvert --to html mynotebook.ipynb'),
 'mkdocs':('What format is the single configuration file written in?','YAML','configured with a single YAML'),
}


def guide_passages(text):
    for paragraph in re.split(r'\n\s*\n',text):
        lines=[]
        for line in paragraph.splitlines():
            # Exclude large embedded image data and markup-only decorations from the lexical corpus.
            if len(line)>1200 or not line.strip():
                continue
            if sum(map(len,lines))+len(line)>900 and lines:
                yield '\n'.join(lines)
                lines=[]
            lines.append(line.strip())
        if lines:
            yield '\n'.join(lines)


def edition(name,ver):
    msg,description=guide(name,ver)
    origin=read(WORK/'sources'/name/ver/'origin.json')
    docs=[]
    def add(section,key,label,quote):
        docs.append(dict(id=content_hash([name,ver,section,key,quote])[:24],family=name,version=ver,
                         section=section,key=key,text=label+'\n'+quote,quote=quote))
    py=msg.get('Requires-Python')
    floor=next((v.version for v in SpecifierSet(str(py or '')) if v.operator=='>='),None)
    if py:
        add('python','python','Python interpreter compatibility, minimum version (Requires-Python)','Requires-Python: '+py)
    facts=dependency_facts(msg)
    for line in dict.fromkeys(msg.get_all('Requires-Dist',[])):
        from packaging.requirements import Requirement
        req=Requirement(line)
        from packaging.utils import canonicalize_name
        tag=re.fullmatch(r'extra == "([\w.\-]+)"',str(req.marker or ''))
        group=tag[1] if tag else ('conditional' if req.marker else 'base')
        dep=canonicalize_name(req.name)
        add('dependency',group+'/'+dep,'Dependency '+dep+' in group '+group+'; declared version constraint','Requires-Dist: '+line)
    for i,para in enumerate(guide_passages(description)):
        add('guide',str(i),name+' project guide',para)
    assert len(docs)==len({r['id'] for r in docs})
    return dict(origin=origin,documents=docs),floor,facts


def bank():
    editions={}
    questions=[]
    for theme,name,old,new in candidates():
        if name not in GUIDES: continue
        old_doc,old_py,a=edition(name,old)
        new_doc,new_py,b=edition(name,new)
        assert old_doc['origin']['uploaded']<new_doc['origin']['uploaded']
        editions[name]=dict(old=old_doc,new=new_doc)
        def key_order(k):
            return (k[0]!='base',k)
        changed=sorted((k for k in a.keys()&b.keys() if Version(a[k][0])!=Version(b[k][0])),key=key_order)
        deleted=sorted(a.keys()-b.keys(),key=key_order)
        assert changed and deleted,name
        def slots(key):
            group,dep=key
            label='unconditional base requirements' if group=='base' else f'requirements conditional only on the "{group}" extra'
            return f'What explicit inclusive minimum (>=) is specified for {dep} in the {label}?',group+'/'+dep
        def field(edition,section,key,value,needle=None):
            if value is None:
                return None
            hits=[r for r in edition['documents'] if r['section']==section and (key is None or r['key']==key)
                  and (needle is None or needle.casefold() in r['quote'].casefold())]
            assert hits,(name,section,key,value,needle)
            return dict(value=value,citations=[r['id'] for r in hits],quote=hits[0]['quote'])
        def dep_slot(k):
            question,key=slots(k)
            def get(doc,facts):
                return field(doc,'dependency',key,facts[k][0],'Requires-Dist: '+facts[k][1]) if k in facts else None
            return question,get(old_doc,a),get(new_doc,b)
        py_q='What inclusive lower bound does Requires-Python set for the Python interpreter?'
        py_slot=(py_q,field(old_doc,'python','python',old_py),field(new_doc,'python','python',new_py))
        first=py_slot if old_py and new_py and Version(old_py)!=Version(new_py) else dep_slot(changed.pop(0))
        second=dep_slot(changed.pop(0))
        ask,ans,anchors=GUIDES[name]
        anchors=(anchors,anchors) if isinstance(anchors,str) else anchors
        stable=(ask,field(old_doc,'guide',None,ans,anchors[0]),field(new_doc,'guide',None,ans,anchors[1]))
        assert all(ans.casefold() in x['quote'].casefold() for x in stable[1:]),name
        # Ensure deletion means the specific scoped >= assertion disappeared, not a parser conflict.
        def actually_gone(k):
            group,dep=k
            return not any(r['section']=='dependency' and r['key']==group+'/'+dep and '>=' in r['quote'].split(';')[0]
                           for r in new_doc['documents'])
        gone=dep_slot(next(k for k in deleted if actually_gone(k)))
        extra=dep_slot(changed[0]) if changed else second
        def emit(kind,pieces):
            prompt=' '.join(piece[0] for piece in pieces)
            questions.append(dict(id=name+'/'+kind,family=name,theme=theme,kind=kind,
                        question=f'For {name}, '+prompt[0].lower()+prompt[1:],
                        old=[p[1] for p in pieces if p[1]],new=[p[2] for p in pieces if p[2]]))
        for kind,slot in [('change1',first),('change2',second),('stable',stable),('removed',gone)]:
            emit(kind,[slot])
        emit('two_sources',[extra,stable])
    assert len(editions)==24 and len(questions)==120 and len({r['id'] for r in questions})==120
    assert Counter(r['theme'] for r in questions)==dict(models=40,data=40,tools=40)
    return editions,questions


def freeze():
    editions,questions=bank()
    spec=dict(edition_hash=content_hash(editions),bank_hash=content_hash(questions),
              material='24 independent project release guides (README and wheel compatibility records), eight families per topic; purposefully selected for two changes, one deletion and a supported stable guide fact',
              source='two historical PyPI wheels per family, fixed releases and file hashes; no live latest-version scraping at replay',
              scope='explicit inclusive minima under the given marker scope; deleted means the declared >= record no longer exists in that scope',
              prior='distinct upstream releases from the four-domain withdrawal corpus; subjects independently sourced, 5 related questions per source',
              evidence='each slot requires exact normalized content plus citation to a supporting fragment in the current release; cross-source needs both source sections')
    file=OUT/'bank_protocol.json'
    if file.exists():
        assert read(file)['spec']==spec and read(WORK/'bank.json')==questions and read(WORK/'editions.json')==editions
    else:
        write_json(WORK/'bank.json',questions)
        write_json(WORK/'editions.json',editions)
        write_json(file,dict(spec=spec,frozen_at=now()))
    write_json(OUT/'sources.json',[dict(family=n,**{s:e['origin'] for s,e in stages.items()}) for n,stages in editions.items()])
    return editions,questions


if __name__=='__main__':
    versions,qs=freeze()
    print(len(versions),len(qs))
