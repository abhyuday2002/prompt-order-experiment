import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from orders import blocks
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.3,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
navy='#193652';teal='#007569';rust='#ac4b21'
fig,ax=plt.subplots(figsize=(3.08,1.52))
for k,order in enumerate(blocks(8)):
    y=3-k
    ax.text(-.27,y+.38,['000','011','101','110'][k],va='center',ha='right',fontfamily='monospace',fontsize=10)
    for j,item in enumerate(order):
        ax.add_patch(Rectangle((j,y),.95,.78,facecolor=[navy,'#486B8E',teal,'#975028'][item//2]))
        ax.text(j+.477,y+.36,chr(97+item),color='white',ha='center',va='center',fontsize=10)
ax.set(xlim=(-1.8,8.05),ylim=(-.08,4.5));ax.axis('off')
ax.text(-.3,4.04,'ABC',ha='right',fontsize=9);ax.text(0,4.04,'Order of records',fontsize=9)
fig.tight_layout(pad=0);fig.savefig('order.pdf',bbox_inches='tight',pad_inches=.02)
fig,axes=plt.subplots(1,2,figsize=(6.32,2.27))
x=pd.read_csv('spectra.csv');a=x[x.cosine==1].groupby('method').mean(numeric_only=True)
names=['A','B','C','AB','AC','BC','ABC']
v=a.loc[['mask'+str(i) for i in [1,2,4,3,5,6,7]],'energy'].values
ax=axes[0];ax.bar(names,v,color=[navy]*3+[rust]*3+[teal])
ax.set_yscale('log');ax.set_ylim(.003,.34);ax.set_ylabel('Residual energy (log scale)');ax.set_title('Which interaction survives?',fontsize=10,pad=7)
ax.tick_params(axis='x',labelsize=8)
ax=axes[1]
d=pd.read_csv('retrieval.csv').query('dim==48 and n==128').set_index('method')
for id,col,lab in [('half',rust,'Half-turn'),('block',teal,'Parity')]:
    ax.plot([4,8,16,32],d.loc[[id+str(i) for i in [4,8,16,32]],'var']*1000,'o-',label=lab,color=col,lw=1.6,markersize=4)
ax.set(xscale='log',ylabel='Score variance × 1,000',ylim=(0,30));ax.set_xticks([4,8,16,32],['4','8','16','32']);ax.minorticks_off();ax.legend(frameon=False,fontsize=8.5);ax.set_title('Independent four-pass groups',fontsize=10,pad=7);ax.set_xlabel('Total passes')
fig.tight_layout(pad=.3,w_pad=1.15);fig.savefig('energy.pdf',bbox_inches='tight',pad_inches=.03)
