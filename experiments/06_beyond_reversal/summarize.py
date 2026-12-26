from glob import glob
import pandas as pd
import numpy as np
def read(folder):
    return pd.concat([pd.read_csv(f) for f in sorted(glob(folder+'/*.csv'))],ignore_index=True)
if __name__=='__main__':
    a=read('raw').groupby(['arch','dim','n','method','seed'])[['acc','flip','var']].mean()
    a.to_csv('retrieval_seeds.csv')
    a=a.groupby(['arch','dim','n','method']).mean();a.to_csv('retrieval.csv')
    b=read('text').groupby(['domain','shots','gain','method'])[['acc','flip','var']].mean()
    b.to_csv('messages.csv')
    print(a.loc['delta',48].unstack(0).round(5).to_string())
    print(b.groupby(['gain','shots','method']).mean().unstack([0,1])['acc'].round(5).to_string())
    print(b.groupby(['gain','shots','method']).mean().unstack([0,1])['var'].round(6).to_string())
