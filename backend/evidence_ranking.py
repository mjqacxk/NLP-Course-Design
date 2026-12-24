"""Experimental lexical coverage reranker over an existing candidate pool; no model calls."""

import math
import re

from backend.text_baseline import tokens

VERSION='query-coverage-v1'
STOP={'what','which','how','the','and','of','in','is','are','nlp','课件','什么','如何','根据','请问','是否','给出','分别','模型'}


def rerank(question, candidates):
    """Rank evidence only, never inspect reference answers or expand the candidate pool."""
    terms=set(t.casefold() for t in tokens(question) if len(t)>1 and t.casefold() not in STOP)
    anchors=set(t.casefold() for t in re.findall(r'[A-Za-z][A-Za-z0-9-]{1,}',question) if t.casefold() not in STOP)
    bags=[set(t.casefold() for t in tokens(row['text'])) for row in candidates]
    counts={t:sum(t in bag for bag in bags) for t in terms}
    weights={t:math.log(1+len(candidates)/(1+counts[t])) for t in terms}
    total=sum(weights.values()) or 1
    result=[]
    for rank,(row,bag) in enumerate(zip(candidates,bags)):
        text=row['text'].casefold()
        # Word boundaries prevent HMM matching inside an unrelated longer acronym.
        matched=[t for t in anchors if re.search(r'(?<![a-z0-9])'+re.escape(t)+r'(?![a-z0-9])',text)]
        subject=len(matched)/len(anchors) if anchors else 0
        coverage=sum(weights[t] for t in terms & bag)/total
        score=subject+coverage+0.05/(rank+1)
        result.append((score,rank,{**row,'rerank':{'policy':VERSION,'score':score,'subject_coverage':subject,
            'term_coverage':coverage,'matched_subjects':sorted(matched),'original_rank':rank+1}}))
    return [row for _,_,row in sorted(result,key=lambda r:(-r[0],r[1]))]
