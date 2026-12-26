"""Four-pass order study on a frozen Qwen model. Resumable, one file per query.

python study.py                                   offline checks
python study.py --run --cell A [--workers 2]      run or resume a cell of PROTOCOL.md
python study.py --pack --cell A                   join a finished cell into results/A.npz
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'06_beyond_reversal'))
from orders import cube, blocks, rotations, design   # switch weights A=1, B=2, C=4
Q05,Q15='Qwen/Qwen2.5-0.5B-Instruct','Qwen/Qwen2.5-1.5B-Instruct'
CELLS={'A':(Q05,8,800),'B':(Q15,8,800),'C':(Q05,16,400),'D':(Q15,16,400)}
STARTS=2; SEED=90210; WORDS=['negative','positive']; PILOT_SEED,PILOT_N=2027,64

def positions(n):
    """Index rows: the eight cube settings, then the three extra Recursive orders when they differ from PARITY."""
    c=cube(n); return c if n<16 else np.concatenate([c,design(n,4)[1:]])

def test():
    for n in (8,16,32):
        s=lambda a:{tuple(map(int,r)) for r in a}
        c=cube(n); assert len(s(c))==8
        assert s(c[[0,3,5,6]])==s(blocks(n)) and s(c[[0,1,6,7]])==s(rotations(n))
        assert (s(design(n,4))==s(blocks(n)))==(n==8)
        assert len(positions(n))==(8 if n==8 else 11)
    print('Order checks passed.')

def worker(cell,part,parts,limit):
    import torch, transformers, datasets
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name,shots,total=CELLS[cell]; torch.set_num_threads(max(1,4//parts))
    out=HERE/'results'/cell; out.mkdir(parents=True,exist_ok=True)
    ds=load_dataset('stanfordnlp/sst2'); tr,va=ds['train'],ds['validation']
    clean=lambda t:' '.join(t.lower().split())
    seen={clean(s) for s in va['sentence']}; pools=[[],[]]
    for j,(s,y) in enumerate(zip(tr['sentence'],tr['label'])):
        c=clean(s)
        if len(c)>12 and c not in seen: pools[y].append(j); seen.add(c)
    pilot=set(np.random.default_rng(PILOT_SEED).choice(len(va),PILOT_N,replace=False).tolist())
    rest=np.array([i for i in range(len(va)) if i not in pilot])
    qs=np.random.default_rng(SEED).permutation(rest)[:total]; assert len(qs)==total
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,dtype=torch.bfloat16).eval()
    ids=[tok.encode(' '+w,add_special_tokens=False) for w in WORDS]; assert all(len(i)==1 for i in ids)
    ids=[i[0] for i in ids]; P=positions(shots)
    meta=dict(cell=cell,model=name,revision=model.config._commit_hash,shots=shots,queries=total,starts=STARTS,seed=SEED,
              dtype='bfloat16',batch=1,label_ids=ids,torch=torch.__version__,transformers=transformers.__version__,
              datasets=datasets.__version__,fingerprints=[tr._fingerprint,va._fingerprint],numpy=np.__version__)
    cfg=out/'config.json'
    if part==0 and not cfg.exists(): cfg.write_text(json.dumps(meta,indent=1))
    elif cfg.exists() and json.loads(cfg.read_text())!=meta: raise RuntimeError('Configuration changed')
    lines=lambda i:f"Review: {tr[int(i)]['sentence'].strip()}\nSentiment: {WORDS[tr[int(i)]['label']]}\n\n"
    t0=time.time(); done=0
    for k in range(part,min(total,limit or total),parts):
        path=out/f'q{k:04}.npz'
        if path.exists(): continue
        r=np.random.default_rng([SEED,shots,k])           # same sets and orders for both models
        s=np.concatenate([r.choice(p,shots//2,replace=False) for p in pools])
        orders=np.stack([r.permutation(s)[P] for _ in range(STARTS)]); q=va[int(qs[k])]
        a=np.empty((STARTS,len(P),2),'f')
        with torch.inference_mode():
            for i in np.ndindex(a.shape[:2]):
                x=tok(''.join(map(lines,orders[i]))+f"Review: {q['sentence'].strip()}\nSentiment:",return_tensors='pt')
                h=model.model(**x,use_cache=False).last_hidden_state[:,-1]
                a[i]=model.lm_head(h)[0,ids].float().numpy()
        assert np.isfinite(a).all()
        tmp=out/f'.tmp{part}.npz'; np.savez_compressed(tmp,logits=a,orders=orders,index=qs[k],label=q['label']); tmp.replace(path)
        done+=1
        if done%20==0: print(cell,part,k,f'{(time.time()-t0)/done:.2f}s/query',flush=True)

def pack(cell):
    """Stack the per-query files in query order. All arrays keep their dtype."""
    fs=sorted((HERE/'results'/cell).glob('q*.npz')); assert len(fs)==CELLS[cell][2],(cell,len(fs))
    D=[np.load(f) for f in fs]; np.savez_compressed(HERE/'results'/f'{cell}.npz',**{k:np.stack([d[k] for d in D]) for k in D[0].files})
    print(cell,len(fs),'queries packed')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',action='store_true'); p.add_argument('--pack',action='store_true'); p.add_argument('--cell',choices=CELLS)
    p.add_argument('--workers',type=int,default=2); p.add_argument('--part',type=int); p.add_argument('--limit',type=int)
    a=p.parse_args(); test()
    if a.pack: pack(a.cell); sys.exit()
    if a.run and a.part is None:
        c=[subprocess.Popen([sys.executable,__file__,'--run','--cell',a.cell,'--workers',str(a.workers),'--part',str(i)]
            +(['--limit',str(a.limit)] if a.limit else [])) for i in range(a.workers)]
        sys.exit(max(x.wait() for x in c))
    if a.run: worker(a.cell,a.part,a.workers,a.limit)
