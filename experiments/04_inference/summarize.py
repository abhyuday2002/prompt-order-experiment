import pandas as pd
import numpy as np
from itertools import combinations
s=pd.read_csv('seeds.csv')
assert len(s)==280
assert np.allclose(s.raw-s.noise,s.adjusted)
out=[]
for key,d in s.groupby(['model','length','near']):
    for a,b in combinations(['single','reverse','shuffle1','third3','sixth6','tenth3','shuffle3'],2):
        def get(x):return d[d.policy==x].set_index('seed').select_dtypes('number')
        t=get(b)-get(a)
        row=dict(zip(['model','length','near'],key),A=a,B=b)
        for m in ['accuracy','raw','adjusted','passes']:
            v=t[m];mean=v.mean();width=2.776445*v.sem()
            row.update({m:mean,m+'_low':mean-width,m+'_high':mean+width})
        row['reversed']=row['raw']*row['adjusted']<0
        row['opposite_seeds']=((t.raw*t.adjusted)<0).sum()
        out.append(row)
pd.DataFrame(out).to_csv('contrasts.csv',index=False)
t=s.groupby(['model','length','near','policy']).mean().drop(columns='seed')
t.to_csv('means.csv')
print(t.loc['delta',32].round(5).to_string())
