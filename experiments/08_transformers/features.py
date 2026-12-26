"""Optional reconstruction from locally installed GNU gettext catalogs."""
import gettext,re,unicodedata,hashlib,os,json
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
languages='de es fr it nl pl pt_BR sv'.split()
domains=['gimp30','gtk30-properties','inkscape','glib20','thunar','kio6']
def clean(x):
    x=unicodedata.normalize('NFC',x.split('\x04')[-1].lower())
    return ' '.join(re.findall(r'[^\W\d_]+',x))
def build():
    dest={};metadata={};seen=set();seenkey=set()
    for dom in domains:
        tables=[]
        for lang in languages:
            p=Path(os.getenv('CATALOGS','/usr/share/locale'))/lang/'LC_MESSAGES'/(dom+'.mo')
            with open(p,'rb') as f:tr=gettext.GNUTranslations(f)
            metadata[dom+':'+lang]=[tr.info().get('project-id-version',''),hashlib.sha256(p.read_bytes()).hexdigest()]
            tables.append({k:clean(v) for k,v in tr._catalog.items() if isinstance(k,str) and k})
        rows=[]
        for k in sorted(set.intersection(*(set(d) for d in tables))):
            row=[d[k] for d in tables]
            if len(set(row))!=8 or clean(k) in seenkey or seen.intersection(row) or min(map(len,row))<12:continue
            seen.update(row);seenkey.add(clean(k));rows.append(row)
        dest[dom]=np.array(rows);print(dom,len(rows))
    json.dump(metadata,open('catalogs.json','w'),indent=1)
    train=np.concatenate([dest[k] for k in domains[:2]]).ravel()
    vec=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=6,sublinear_tf=True)
    x=vec.fit_transform(train);sv=TruncatedSVD(n_components=96,random_state=717).fit(x)
    center=sv.transform(x).mean(0)
    def project(z):return normalize(sv.transform(vec.transform(z.ravel()))-center).reshape(len(z),8,96).astype('float32')
    np.savez_compressed('projections.npz',**{k:project(z) for k,z in dest.items()})
if __name__=='__main__':build()
