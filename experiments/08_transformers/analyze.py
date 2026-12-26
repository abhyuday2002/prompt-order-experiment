from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import t
def analysis():
    files=sorted(Path('results').glob('*.csv'));assert len(files)==20
    df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    assert not df.isna().any().any() and not df.duplicated(['mode','seed','domain','n','episode','method']).any()
    v=['variance','accuracy','disagreement','energy']
    agg=df.groupby(['mode','n','method','seed'])[v].mean()
    agg.to_csv('seeds.csv')
    avg=agg.groupby(level=[0,1,2]).mean()
    avg.to_csv('averages.csv')
    counts=df[df.method=='one'].groupby('mode').size()
    print(counts,counts.sum()*16,counts.sum()*16*24)
    def add(row,prefix,x):
        delta=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        row[prefix]=x.mean();row[prefix+'_lo']=x.mean()-delta;row[prefix+'_hi']=x.mean()+delta
        row[prefix+'_positive']=(x>0).sum()
    table=[]
    for (m,n),sub in agg.groupby(level=[0,1]):
        if m=='set':continue
        pivot=sub.droplevel([0,1]).unstack(0)
        for base in ['half','iid4','pairs','one']:
            row=dict(model=m,n=n,baseline=base)
            add(row,'variance_drop',100*(1-pivot.variance.parity/pivot.variance[base]))
            add(row,'gain_pp',100*(pivot.accuracy.parity-pivot.accuracy[base]))
            add(row,'flip_drop_pp',100*(pivot.disagreement[base]-pivot.disagreement.parity))
            add(row,'energy_gap',pivot.energy[base]-pivot.energy.parity)
            table.append(row)
    d=pd.DataFrame(table);d.to_csv('effects.csv',index=False)
    print(d[d.baseline=='half'].iloc[:,:15].round(3).to_string(index=False))
    print(avg.xs(128,level=1).round(5).to_string())
    print(avg.loc['split'].xs('parity',level='method'))
    print('max inv',df.loc[df['mode']=='set','variance'].max())
    print(agg.loc['split',128,'half']);print(agg.loc['split',128,'parity'])
    print(d[d.n==128].iloc[:,:11].round(3).to_string(index=False))
def gpt():
    pred=np.loadtxt('gpt.txt',dtype=str);a=np.loadtxt('truth.txt',dtype=str)
    print('GPT', (pred==a).sum(1),np.any(pred!=pred[0],0).sum())
    rows=[]
    for group,name in [([0,1,6,7],'half'),([0,3,5,6],'parity'),(range(8),'all8')]+[([i],str(i)) for i in range(8)]:
        y=pred[group];classes=np.unique(a)
        count=(y[:,:,None]==classes).sum(0);top=count==count.max(1,keepdims=True)
        prob=(top*(a[:,None]==classes)).sum(1)/top.sum(1)
        rows.append((name,prob.sum(),(top.sum(1)>1).sum(),prob.mean()))
    d=pd.DataFrame(rows,columns=['method','expected_correct','tied','accuracy'])
    print(d);d.to_csv('pilot.csv',index=False)
if __name__=='__main__':analysis();gpt()
