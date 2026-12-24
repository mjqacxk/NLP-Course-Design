"""Percentile intervals that resample source families within topic."""
from collections import defaultdict
import numpy as np


def clustered(rows,values):
    groups=defaultdict(lambda:defaultdict(list))
    for r,v in zip(rows,values,strict=True):
        groups[r['theme']][r['family']].append(v)
    rng=np.random.default_rng(20261203)
    totals=np.zeros(10000)
    counts=np.zeros(10000)
    for theme in sorted(groups):
        units=[groups[theme][k] for k in sorted(groups[theme])]
        idx=rng.integers(len(units),size=(len(totals),len(units)))
        totals+=np.array([sum(u) for u in units])[idx].sum(axis=1)
        counts+=np.array([len(u) for u in units])[idx].sum(axis=1)
    return dict(mean=float(np.mean(values)),ci95=np.quantile(totals/counts,[.025,.975]).tolist(),
                families=sum(map(len,groups.values())))
