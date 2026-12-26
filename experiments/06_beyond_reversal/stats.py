from summarize import *
from scipy.stats import t
rows=[]
def contrast(a,label,control,proposed='block4'):
    x,y=[a.xs(i,level='method') for i in [proposed,control]]
    z=(x-y)*100;z['var']=100*(1-x['var']/y['var'])
    for col in ['acc','flip','var']:
        v=z[col];w=v.sem()*t.ppf(.975,len(v)-1)
        rows.append((label,proposed,control,col,v.mean(),v.mean()-w,v.mean()+w,v.min(),v.max()))
a=pd.read_csv('retrieval_seeds.csv').set_index(['arch','dim','n','seed','method']).sort_index()
m=read('neural').groupby(['seed','domain','method'])[['acc','flip','var']].mean()
m.to_csv('text_seeds.csv');m.groupby(['domain','method']).mean().to_csv('text_domains.csv')
m=m.groupby(['seed','method']).mean()
m.groupby('method').mean().to_csv('text_means.csv')
for alt in ['pairs4','half4','iid4','tree4','ortho4']:
    contrast(a.loc['delta',48,128],'recall',alt)
    contrast(m,'language',alt)
for b in (8,16,32):contrast(a.loc['delta',48,128],'recall','half'+str(b),'block'+str(b))
out=pd.DataFrame(rows,columns='task method control metric mean lo hi min max'.split())
out.to_csv('contrasts.csv',index=False)
print(out.query("control in ['pairs4','half4','tree4']").round(5).to_string(index=False))
print(pd.read_csv('text_domains.csv').query("method in ['block4','half4','centroid']").round(6))
s=read('source').groupby(['gain','language','method'])[['acc','flip','var']].mean()
s.to_csv('source_by_language.csv');s.groupby(['gain','method']).mean().to_csv('source_means.csv')
print(s.groupby(['gain','method']).mean().round(6))
for g in [.5,1.]:
    x=s.loc[g];y=x.xs('block4',level=1);z=x.xs('half4',level=1);print(1-y['var']/z['var'])
read('terms').groupby('method')[['energy','acc','flip','var']].mean().to_csv('term_means.csv')
