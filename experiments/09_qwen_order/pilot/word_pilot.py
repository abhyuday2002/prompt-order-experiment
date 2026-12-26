import sys,time,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'07_order_pilot'))
from study import orbit
from datasets import load_dataset
from transformers import AutoModelForCausalLM,AutoTokenizer
name,shots,Q,R,out,part=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),Path(sys.argv[5]),int(sys.argv[6])
torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=True)
ds=load_dataset('stanfordnlp/sst2');tr,va=ds['train'],ds['validation']
tok=AutoTokenizer.from_pretrained(name);m=AutoModelForCausalLM.from_pretrained(name,dtype=torch.bfloat16).eval()
Y=np.array(tr['label']);ex={' '.join(s.lower().split()) for s in va['sentence']}
ok=np.array([len(s)>12 and ' '.join(s.lower().split()) not in ex for s in tr['sentence']])
pools=[np.flatnonzero((Y==c)&ok) for c in (0,1)];W=['negative','positive']
ids=[tok.encode(' '+w)[0] for w in W]
qs=np.random.default_rng(2027).choice(len(va),Q,replace=False)
for k in range(part,Q,2):
    r=np.random.default_rng([2027,shots,k]);s=np.concatenate([r.choice(p,shots//2,replace=False) for p in pools])
    a=np.zeros((R,8,2));q=va[int(qs[k])]
    for i in range(R):
        for j,o in enumerate(orbit(r.permutation(s))):
            t=''.join(f"Review: {tr[int(e)]['sentence'].strip()}\nSentiment: {W[tr[int(e)]['label']]}\n\n" for e in o)+f"Review: {q['sentence'].strip()}\nSentiment:"
            with torch.inference_mode():
                a[i,j]=m.lm_head(m.model(**tok(t,return_tensors='pt'),use_cache=False).last_hidden_state[:,-1]).float()[0,ids].numpy()
    np.savez(out/f'q{k:05}.npz',logits=a,label=q['label'],index=qs[k])
