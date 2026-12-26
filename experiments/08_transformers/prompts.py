"""Rebuild the Spanish message pilot from the same version of local catalogs. Only read local fixtures."""
from features import languages,domains,clean
import gettext,hashlib,json
from pathlib import Path
import numpy as np
from orders import cube

def prepare():
    paths=Path('/usr/share/locale');manifest=json.loads(Path('catalogs.json').read_text())
    seen=set();sk=set();items=[]
    for dom in domains:
        tables=[]
        for lang in languages:
            path=paths/lang/'LC_MESSAGES'/(dom+'.mo')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest[dom+':'+lang][1]
            with path.open('rb') as stream:tr=gettext.GNUTranslations(stream)
            tables.append({k:clean(v) for k,v in tr._catalog.items() if isinstance(k,str) and k})
        keep=[]
        for k in sorted(set.intersection(*(set(t) for t in tables))):
            row=[d[k] for d in tables]
            if len(set(row))!=8 or clean(k) in sk or seen.intersection(row) or min(map(len,row))<12:continue
            seen.update(row);sk.add(clean(k))
            if 18<=len(row[1])<=80:keep.append(row[1])
        items.append(keep)
    rng=np.random.default_rng(3317)
    support=[];questions=[]
    for rows,label in zip(items[2:],'WZXQ'):
        v=rng.choice(rows,12,replace=False)
        support.extend((x,label) for x in v[:4])
        questions.extend((x,label) for x in v[4:])
    rng.shuffle(support);rng.shuffle(questions)
    Path('prompts').mkdir(exist_ok=True)
    for j,o in enumerate(cube(16)):
        text='Examples\n'+'\n'.join(f'{support[i][0]} => {support[i][1]}' for i in o)+'\nQueries\n'+'\n'.join(f'{k+1}. {x}' for k,(x,y) in enumerate(questions))
        Path(f'prompts/p{j}.txt').write_text(text)
    Path('truth.txt').write_text(' '.join(y for x,y in questions))
if __name__=='__main__':prepare()
