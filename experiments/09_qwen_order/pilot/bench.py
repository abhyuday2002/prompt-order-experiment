import sys,time,resource,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'07_order_pilot'))
from study import orbit
from datasets import load_dataset
from transformers import AutoModelForCausalLM,AutoTokenizer
torch.set_num_threads(4)
name=sys.argv[1]; dt=getattr(torch,sys.argv[2]); shots=int(sys.argv[3]); batches=[int(b) for b in sys.argv[4].split(',')]
ds=load_dataset('stanfordnlp/sst2'); tr,va=ds['train'],ds['validation']
tok=AutoTokenizer.from_pretrained(name); tok.padding_side='left'
m=AutoModelForCausalLM.from_pretrained(name,dtype=dt).eval()
rng=np.random.default_rng(0); Y=np.array(tr['label']); pools=[np.flatnonzero(Y==c) for c in (0,1)]
def prompt(o,q):
    b='Classify review sentiment. A is negative and B is positive. Respond with A or B alone.\n'
    for i in o: b+=tr[int(i)]['sentence'].strip()+' => '+'AB'[tr[int(i)]['label']]+'\n'
    return tok.apply_chat_template([{'role':'user','content':b+q.strip()+' =>'}],tokenize=False,add_generation_prompt=True)
ids=[tok.encode(c)[0] for c in 'AB']
P=[]
for k in range(2):
    s=np.concatenate([rng.choice(p,shots//2,replace=False) for p in pools])
    P+=[prompt(o,va[k]['sentence']) for o in orbit(rng.permutation(s))]
@torch.inference_mode()
def score(ps):
    x=tok(ps,return_tensors='pt',padding=True,add_special_tokens=False)
    pos=(x.attention_mask.cumsum(-1)-1).clamp(min=0)
    h=m.model(**x,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
    l=m.lm_head(h).float(); return l[:,ids].numpy(), l.softmax(-1)[:,ids].sum(-1).numpy(), l.argmax(-1).tolist()
score(P[:2]); ref=None
for b in batches:
    t=time.time(); r=[score(P[i:i+b]) for i in range(0,16,b)]; t=time.time()-t
    a=np.concatenate([x[0] for x in r]); d=a[:,1]-a[:,0]
    if ref is None: ref=d; print('tokens',len(tok(P[0]).input_ids),'mass on A/B',np.concatenate([x[1] for x in r]).round(3)[:4],'top',tok.convert_ids_to_tokens(r[0][2][:4]))
    print(name.split('/')[-1],sys.argv[2],'shots',shots,'batch',b,'s/prompt %.3f'%(t/16),'margin noise vs first batch rms %.4f'%np.sqrt(((d-ref)**2).mean()),'order sd',d.reshape(2,8).std(1,ddof=1).round(3))
print('peak GiB %.2f'%(resource.getrusage(0).ru_maxrss/2**20))
