"""Exploratory follow-up: split explicitly enumerated subquestions, still retrieve four pages."""
import re
from itertools import chain
from research.course_graph_transfer36.study import OUT, ROOT, EMB, load, save, post
from backend.course_graph import CourseGraphService
from backend.course_text_index import CourseTextIndex,index_folder

def run():
    protocol=load(OUT/'protocol.json')
    index=CourseTextIndex(index_folder(ROOT,protocol['text_index']))
    results=[]
    for row in load(OUT/'contexts.json')['rows']:
        if row['group']=='single':continue
        parts=[s.strip()+'？' for s in row['question'].removeprefix('请分别回答：').split('？') if s.strip()]
        assert len(parts)==2
        # Match the published dense arm; the reference pages only enter evaluation below.
        ranks=[]
        for part in parts:
            v=post(EMB+'/v1/embeddings',dict(input=part,model='bge-m3-fp16-local'))['data'][0]['embedding']
            ranks.append([f"{CourseGraphService.chapter_of(r['name'])},{r['page_start']}" for r in index.search(v,limit=4)])
        selected=list(dict.fromkeys(chain.from_iterable(zip(*ranks))))[:4]
        refs=set(f['page'] for f in row['facts'])
        results.append(dict(id=row['id'],group=row['group'],selected=selected,subqueries=parts,
                            joint=refs.issubset(row['arms']['text']),split=refs.issubset(selected)))
    save(OUT/'exploratory_split.json',results)
    for group in ('within','cross'):
        subset=[r for r in results if r['group']==group]
        print(group,sum(r['joint'] for r in subset),sum(r['split'] for r in subset))
if __name__=='__main__':run()
