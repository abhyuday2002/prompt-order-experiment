import pandas as pd
import numpy as np
from scipy.stats import t
d=pd.read_csv('learned.csv')
s=d.groupby(['model','length','seed','method'])[['accuracy','variance','disagree']].mean()
s.to_csv('learned_seeds.csv')
s.groupby(['model','length','method']).mean().to_csv('learned_means.csv')
rows=[]
for (m,l),p in s.groupby(['model','length']):
    for a,b in [('half4','pairs4'),('half4','iid4'),('rev2','iid2'),('half8','pairs8'),('half8','quarters8')]:
        x=p.xs(a,level='method');y=p.xs(b,level='method')
        for k in x.columns:
            v=(x[k]-y[k])*100 if k!='variance' else 100*(1-x[k]/y[k])
            w=v.sem()*t.ppf(.975,len(v)-1)
            rows.append((m,l,a,b,k,v.mean(),v.mean()-w,v.mean()+w,v.min(),v.max()))
out=pd.DataFrame(rows,columns='model length design comparator metric mean low high minimum maximum'.split())
out.to_csv('effects.csv',index=False)
print(out.query('design=="half4" and comparator=="pairs4" and model=="delta"').round(4).to_string(index=False))
g=pd.read_csv('digits.csv').groupby(['shots','gain','method','fold'])[['accuracy','variance','disagree']].mean()
g.to_csv('digit_folds.csv');g.groupby(['shots','gain','method']).mean().to_csv('digit_means.csv')
