"""Acquire pinned, publicly released installation specifications and project guides."""
from concurrent.futures import ThreadPoolExecutor
from email.parser import BytesParser
from email.policy import compat32
from pathlib import Path
import hashlib
import re

import requests
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from research.public_benchmark import ROOT, sha256
from research.reproduction_io import write_json
from research.paper_protocol import content_hash
from research.bc_packing_ablation import read

OUT = ROOT/'research/versioned_materials'
WORK = ROOT/'data/reproduction_local/versioned_materials'
# Ordered candidates and historical release pairs. Selection only uses source facts.
CANDIDATES = {
    'models': '''scikit-learn 0.24.2 1.6.1
transformers 4.11.3 4.49.0
spacy 3.1.7 3.8.4
sentence-transformers 2.2.2 3.4.1
librosa 0.8.1 0.11.0
statsmodels 0.12.2 0.14.4
gensim 3.8.3 4.3.3
optuna 2.7.0 4.2.1
imbalanced-learn 0.8.1 0.13.0
datasets 1.18.4 3.3.2
accelerate 0.12.0 1.4.0
torchmetrics 0.7.3 1.6.2
lightgbm 3.2.1 4.6.0
umap-learn 0.5.1 0.5.7''',
    'data': '''pandas 1.2.5 2.2.3
scipy 1.6.3 1.15.2
xarray 0.18.2 2025.1.2
dask 2021.11.2 2025.2.0
astropy 4.3.1 7.0.1
scikit-image 0.18.3 0.25.2
zarr 2.10.3 3.0.5
bokeh 2.4.1 3.6.3
matplotlib 3.4.3 3.10.1
seaborn 0.11.2 0.13.2
altair 4.1.0 5.5.0
numba 0.54.1 0.61.0
geopandas 0.10.2 1.0.1
arviz 0.11.4 0.20.0''',
    'tools': '''sphinx 4.2.0 8.2.3
pytest 6.2.5 8.3.5
ipython 7.28.0 8.32.0
jupyterlab 3.2.0 4.3.5
black 21.10b0 25.1.0
tox 3.24.4 4.24.1
virtualenv 20.8.1 20.29.2
poetry 1.1.11 2.1.1
nbconvert 6.2.0 7.16.6
mkdocs 1.2.3 1.6.1
pre-commit 2.15.0 4.1.0
twine 3.4.2 6.1.0
hatchling 1.8.1 1.27.0
coverage 5.5 7.6.12'''}


def candidates():
    return [(theme,*line.split()) for theme,lines in CANDIDATES.items() for line in lines.splitlines()]


def cached_get(url):
    response=requests.get(url,timeout=45,headers={'User-Agent':'NLP-course-revision-study/1.0',
                          'Accept':'application/vnd.pypi.simple.v1+json' if '/simple/' in url else '*/*'})
    response.raise_for_status()
    return response


def fetch_release(name,version):
    folder=WORK/'sources'/name/version
    stamp=folder/'origin.json'
    if stamp.exists():
        meta=read(stamp)
        assert sha256(folder/'METADATA')==meta['metadata_sha256']
        return meta
    info=cached_get(f'https://pypi.org/pypi/{name}/{version}/json').json()
    wheels=sorted((r for r in info['urls'] if r['filename'].endswith('.whl') and not r['yanked']),
                  key=lambda r:('none-any' not in r['filename'],'manylinux' not in r['filename'],r['filename']))
    if not wheels:
        raise ValueError('no released wheel')
    wheel=wheels[0]
    listing=cached_get(f'https://pypi.org/simple/{name}/').json()
    entry=next(f for f in listing['files'] if f['filename']==wheel['filename'])
    assert entry['hashes']['sha256']==wheel['digests']['sha256']
    expected=entry.get('core-metadata') or entry.get('dist-info-metadata')
    if not isinstance(expected,dict) or 'sha256' not in expected:
        raise ValueError('no published metadata digest')
    url=wheel['url']+'.metadata'
    data=cached_get(url).content
    assert hashlib.sha256(data).hexdigest()==expected['sha256']
    msg=BytesParser(policy=compat32).parsebytes(data)
    assert canonicalize_name(msg['Name'])==canonicalize_name(name) and msg['Version']==version
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'METADATA').write_bytes(data)
    meta=dict(name=name,version=version,page=f'https://pypi.org/project/{name}/{version}/',url=url,
              metadata_sha256=expected['sha256'],wheel_sha256=wheel['digests']['sha256'],wheel=wheel['filename'],
              uploaded=wheel['upload_time_iso_8601'])
    write_json(stamp,meta)
    return meta


def guide(name,version):
    folder=WORK/'sources'/name/version
    data=(folder/'METADATA').read_bytes()
    assert hashlib.sha256(data).hexdigest()==read(folder/'origin.json')['metadata_sha256']
    # Parse as Unicode: compat32's byte parser exposes raw UTF-8 headers as Header objects.
    from email.parser import Parser
    msg=Parser(policy=compat32).parsestr(data.decode('utf8'))
    description=msg.get_payload() or msg.get('Description','')
    return msg,description


def dependency_facts(msg):
    facts={}
    conflict=set()
    for line in msg.get_all('Requires-Dist',[]):
        req=Requirement(line)
        marker=str(req.marker or '')
        # Do not collapse platform-specific or multi-condition dependency requirements.
        extra=re.fullmatch(r'extra == "([\w.\-]+)"',marker)
        if marker and not extra:
            continue
        group=extra[1] if extra else 'base'
        floors=[s.version for s in req.specifier if s.operator=='>=']
        if len(floors)==1:
            key=(group,canonicalize_name(req.name))
            if key in facts and facts[key][0]!=floors[0]:
                conflict.add(key)
            facts[key]=(floors[0],str(line))
    return {k:v for k,v in facts.items() if k not in conflict}


def fetch_pair(item):
    theme,name,old,new=item
    try:
        for v in (old,new):
            fetch_release(name,v)
        return name,'ok'
    except (ValueError,requests.RequestException,StopIteration) as error:
        return name,str(error)


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=5) as pool:
        result=dict(pool.map(fetch_pair,candidates()))
    write_json(WORK/'acquisition.json',result)
    print(result)
