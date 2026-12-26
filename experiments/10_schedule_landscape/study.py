"""All sixteen position-flip orders of 16 demonstrations, frozen models, three tasks. See PROTOCOL.md.

python study.py                                                   offline checks
python study.py --cell q05-trec --shard 0/1 --workers 4 --until 2026-12-26T22:25   collect until a UTC time
python study.py --prompt q05-trec                                 prompt accuracy on items outside the study
"""
import argparse, datetime, json, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE.parent/'06_beyond_reversal'))
MODELS=dict(q05='Qwen/Qwen2.5-0.5B-Instruct',q15='Qwen/Qwen2.5-1.5B-Instruct',
            s03='HuggingFaceTB/SmolLM2-360M-Instruct',s17='HuggingFaceTB/SmolLM2-1.7B-Instruct')
# dataset, text prefix, label prefix, words
TASKS=dict(sst2=('stanfordnlp/sst2','Review','Sentiment',['negative','positive']),
           trec=('SetFit/TREC-QC','Question','Answer type',['entity','person','place','number']),
           subj=('SetFit/subj','Text','Source',['plot','review']))
N=16; STARTS=2; SEED=61016; HELD=1200
P=np.arange(N)^np.arange(N)[:,None]                         # row m sends position i to i xor m
SPAN=lambda *g:sorted({0,g[0],g[1],g[0]^g[1]})
HALF,PARITY,RECURSIVE=SPAN(15,8),SPAN(12,11),SPAN(11,6)

def test():
    from orders import blocks, rotations, design
    s=lambda a:{tuple(map(int,r)) for r in a}
    assert s(P[HALF])==s(rotations(N)) and s(P[PARITY])==s(blocks(N)) and s(P[RECURSIVE])==s(design(N,4))
    print('Order checks passed.')

def data(task):
    """Balanced query list, demonstration pools and prompt-check items, all disjoint after normalization."""
    from datasets import load_dataset
    name,_,_,words=TASKS[task]; d=load_dataset(name); seen=set(); items=[]
    for split in d:
        if task=='sst2' and split=='test': continue
        t=d[split]; txt=t['sentence' if task=='sst2' else 'text']
        if task=='trec':
            m={'ENTY':0,'HUM':1,'LOC':2,'NUM':3}; lab=[m.get(str(c).split(':')[0],-1) for c in t['label_coarse_original' if 'label_coarse_original' in t.column_names else 'label_original']]
        else: lab=t['label']
        for x,y in zip(txt,lab):
            x=' '.join(x.split()); k=x.lower()
            if y>=0 and 12<len(x)<400 and k not in seen: seen.add(k); items.append((x,int(y)))
    r=np.random.default_rng(SEED); by=[[i for i in r.permutation(len(items)) if items[i][1]==c] for c in range(len(words))]
    h=HELD//len(words); q=np.array([b[:h] for b in by]).T.ravel(); check=np.array([b[h:h+40] for b in by]).T.ravel()
    return items,q,[np.array(b[h+40:]) for b in by],check

def load(cell):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m,task=cell.split('-'); name=MODELS[m]; _,tx,lb,words=TASKS[task]
    tok=AutoTokenizer.from_pretrained(name); model=AutoModelForCausalLM.from_pretrained(name,dtype=torch.bfloat16).eval()
    ids=[tok.encode(' '+w,add_special_tokens=False) for w in words]; assert all(len(i)==1 for i in ids),ids
    ids=[i[0] for i in ids]; items,q,pools,check=data(task)
    def score(order,query):
        s=''.join(f'{tx}: {items[i][0]}\n{lb}: {words[items[i][1]]}\n\n' for i in order)+f'{tx}: {items[query][0]}\n{lb}:'
        with torch.inference_mode():
            h=model.model(**tok(s,return_tensors='pt'),use_cache=False).last_hidden_state[:,-1]
            return model.lm_head(h)[0,ids].float().numpy()
    draw=lambda r:np.concatenate([r.choice(p,N//len(words),replace=False) for p in pools])
    meta=dict(cell=cell,model=name,revision=model.config._commit_hash,task=TASKS[task],label_ids=ids,seed=SEED,held=HELD,
              pools=[len(p) for p in pools],dtype='bfloat16',batch=1,torch=torch.__version__)
    return items,q,check,score,draw,meta

def worker(a,part):
    import torch
    torch.set_num_threads(max(1,4//a.workers)); items,q,_,score,draw,meta=load(a.cell); s,S=map(int,a.shard.split('/'))
    out=HERE/'results'/a.cell; out.mkdir(parents=True,exist_ok=True); path=out/f's{s}of{S}p{part}.npz'
    if part==0: (out/f's{s}of{S}.json').write_text(json.dumps(meta,indent=1))
    R=dict(k=[],logits=[],base=[],index=[],label=[])
    if path.exists(): R={k:list(v) for k,v in np.load(path).items()}
    end=datetime.datetime.fromisoformat(a.until+'+00:00').timestamp(); t0=time.time(); n0=len(R['k'])
    def save(): tmp=out/f'.tmp{s}_{part}.npz'; np.savez_compressed(tmp,**{k:np.array(v) for k,v in R.items()}); tmp.replace(path)
    for k in [k for k in range(len(q)) if k%S==s][part::a.workers]:
        if k in R['k']: continue
        if time.time()>end: break
        r=np.random.default_rng([SEED,k]); d=draw(r); base=np.stack([r.permutation(d) for _ in range(STARTS)])
        x=np.array([[score(b[p],q[k]) for p in P] for b in base]); assert np.isfinite(x).all()
        for i,v in zip(R,(k,x,base,q[k],items[q[k]][1])): R[i].append(v)
        if len(R['k'])%5==0: save()
        if len(R['k'])%20==0: print(a.cell,a.shard,part,len(R['k']),f"{(time.time()-t0)/(len(R['k'])-n0):.1f}s/query",flush=True)
    save(); print(a.cell,a.shard,part,'finished with',len(R['k']),flush=True)

def prompt(cell,n=60):
    items,_,check,score,draw,_=load(cell); r=np.random.default_rng(1); t=time.time()
    x=np.array([score(r.permutation(draw(r)),c) for c in check[:n]]); y=np.array([items[c][1] for c in check[:n]])
    print(cell,f'accuracy {(x.argmax(1)==y).mean():.3f}','predicted',np.bincount(x.argmax(1),minlength=x.shape[1]),f'{(time.time()-t)/n:.2f}s/pass',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--cell'); p.add_argument('--shard',default='0/1'); p.add_argument('--workers',type=int,default=4)
    p.add_argument('--until'); p.add_argument('--part',type=int); p.add_argument('--prompt'); a=p.parse_args()
    if a.prompt: prompt(a.prompt)
    elif a.cell and a.part is not None: worker(a,a.part)
    elif a.cell:
        test(); c=[subprocess.Popen([sys.executable,__file__,*sys.argv[1:],'--part',str(i)]) for i in range(a.workers)]; sys.exit(max(x.wait() for x in c))
    else: test()
