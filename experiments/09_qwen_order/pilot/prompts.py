import sys,time,resource,numpy as np,torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM,AutoTokenizer
name=sys.argv[1];N=int(sys.argv[2]);torch.set_num_threads(4)
ds=load_dataset('stanfordnlp/sst2');tr,va=ds['train'],ds['validation']
tok=AutoTokenizer.from_pretrained(name);tok.padding_side='left'
m=AutoModelForCausalLM.from_pretrained(name,dtype=torch.bfloat16).eval()
r=np.random.default_rng(5);Y=np.array(tr['label']);L=np.array([len(s) for s in tr['sentence']])
pools=[np.flatnonzero((Y==c)&(L>12)) for c in (0,1)];V=np.array(va['label'])
qs=np.concatenate([r.choice(np.flatnonzero(V==c),N//2,replace=False) for c in (0,1)])
sup=[r.permutation(np.concatenate([r.choice(p,4,replace=False) for p in pools])) for _ in qs]
def chat(ms):return tok.apply_chat_template(ms,tokenize=False,add_generation_prompt=True)
def ab(l0,l1):
    def f(o,q):
        b=f'Classify review sentiment. {l0} is negative and {l1} is positive. Respond with A or B alone.\n'
        b+=''.join(tr[int(i)]['sentence'].strip()+' => '+[l0,l1][tr[int(i)]['label']]+'\n' for i in o)
        return chat([{'role':'user','content':b+q.strip()+' =>'}])
    return f,[l0,l1]
def plain(o,q):
    return ''.join(f"Review: {tr[int(i)]['sentence'].strip()}\nSentiment: {['negative','positive'][tr[int(i)]['label']]}\n\n" for i in o)+f'Review: {q.strip()}\nSentiment:'
def turns(o,q):
    ms=[{'role':'system','content':'Classify the sentiment of each review as negative or positive.'}]
    for i in o:ms+=[{'role':'user','content':tr[int(i)]['sentence'].strip()},{'role':'assistant','content':['negative','positive'][tr[int(i)]['label']]}]
    return chat(ms+[{'role':'user','content':q.strip()}])
var={'pilot A/B':ab('A','B'),'pilot swapped':ab('B','A'),'plain words':(plain,[' negative',' positive']),'chat turns':(turns,['negative','positive'])}
y=V[qs]
for k,(f,lab) in var.items():
    ids=[tok.encode(l,add_special_tokens=False) for l in lab];assert all(len(i)==1 for i in ids);ids=[i[0] for i in ids]
    P=[f(o,va[int(q)]['sentence']) for o,q in zip(sup,qs)];t=time.time();d=[];mass=[]
    with torch.inference_mode():
        for p in P:
            x=tok(p,return_tensors='pt',add_special_tokens=False)
            l=m.lm_head(m.model(**x,use_cache=False).last_hidden_state[:,-1]).float()
            d.append((l[0,ids[1]]-l[0,ids[0]]).item());mass.append(l.softmax(-1)[0,ids].sum().item())
    d=np.array(d);auc=((d[y==1][:,None]>d[y==0])+.5*(d[y==1][:,None]==d[y==0])).mean()
    print(f"{name.split('/')[-1]:22s} {k:14s} acc {((d>0)==y).mean():.3f} AUC {auc:.3f} pred-pos {(d>0).mean():.2f} mass {np.mean(mass):.2f} {(time.time()-t)/N:.3f}s/prompt",flush=True)
print('peak GiB %.1f'%(resource.getrusage(0).ru_maxrss/2**20))
