from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
def summarize():
    data=pd.concat([pd.read_csv(f) for f in sorted(Path('intervention').glob('*.csv'))])
    assert not data.duplicated(['model','seed','n','domain','episode','alpha','method']).any()
    d=data.groupby(['model','alpha','method','seed'])[['accuracy','flip','within','between','direct','total']].mean()
    d.to_csv('intervention_seeds.csv')
    rows=[]
    for (m,a),sub in d.groupby(level=[0,1]):
        if len(sub)!=20:continue
        v=sub.droplevel([0,1]).unstack(0)
        row=dict(model=m,alpha=a)
        for k in ['one','half','parity','all8']:
            for field in ['accuracy','flip','direct','total']:
                row[k+'_'+field]=v[field][k].mean()
        for name,x in [('gain',100*(v.accuracy.parity-v.accuracy.half)),
                       ('reduction',100*(1-v.total.parity/v.total.half)),
                       ('direct',100*(1-v.direct.parity/v.direct.half)),
                       ('relative_to_normal',v.total.parity/d.loc[m,1 if m!='causal' else 0,'parity'].total if m!='split' else v.total.parity/v.total.parity)]:
            margin=t.ppf(.975,4)*x.std()/np.sqrt(5)
            row.update({name:x.mean(),name+'_lo':x.mean()-margin,name+'_hi':x.mean()+margin,name+'_wins':(x>0).sum()})
        rows.append(row)
    out=pd.DataFrame(rows)
    out.to_csv('intervention_summary.csv',index=False)
    if len(rows):print(out[['model','alpha','one_accuracy','one_flip','half_total','parity_total','parity_accuracy','parity_flip','reduction','reduction_lo','reduction_hi','direct','relative_to_normal']].round(6).to_string(index=False))
    print('episode counts',data.groupby(['model']).size()/4)
if __name__=='__main__':summarize()

def paired():
    d=pd.read_csv('intervention_seeds.csv')
    rows=[]
    for k in ['causal','bias']:
        z=d[d.model==k].pivot(index='seed',columns=['alpha','method'],values='total')
        def gain(a):return 100*(1-z[a,'parity']/z[a,'half'])
        q=gain(0)-gain(1)
        for i in q.index:rows.append([k,i,gain(0)[i],gain(1)[i],q[i]])
        print(k,q.values,q.mean(),q.mean()+np.array([-1,1])*t.ppf(.975,4)*q.std()/np.sqrt(5))
    pd.DataFrame(rows,columns='model seed reduction_zero reduction_one difference_pp'.split()).to_csv('paired.csv',index=False)
if __name__=='__main__':paired()
