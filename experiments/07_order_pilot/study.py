"""One query per prompt, shared 8-order design. Default is an offline self-test."""
import argparse, json, time
from pathlib import Path
import numpy as np

def orbit(base):
    a=np.asarray(base).reshape(2,2,-1)
    return [np.flip(a,axis=tuple(j for j in range(3) if v&(4>>j))).ravel() for v in range(8)]

def metrics(x,truth):
    # x: query, independent base shuffle, order within cube, candidate logit
    out={}
    for name,indices in {'HALF':[0,4,3,7],'PARITY':[0,3,5,6],'ORBIT8':range(8)}.items():
        s=x[:,:,list(indices)].mean(2)
        s-=s.mean(-1,keepdims=True)
        answers=s.argmax(-1)
        pairs=np.triu_indices(s.shape[1],1)
        out[name]=np.column_stack([(answers==truth[:,None]).mean(1),
            (answers[:,pairs[0]]!=answers[:,pairs[1]]).mean(1),
            s.var(axis=1,ddof=1).sum(1)])
    return out

def summary(x,y):
    m=metrics(x,y)
    print('accuracy, disagreement, centered logit variance')
    for name,vals in m.items(): print(name,vals.mean(0))
    rng=np.random.default_rng(138)
    d=m['PARITY']-m['HALF']
    v=np.array([d[rng.integers(len(y),size=len(y))].mean(0) for _ in range(2000)])
    print('PARITY minus HALF, means and exploratory query-bootstrap 95% intervals')
    print(d.mean(0),np.quantile(v,[.025,.975],axis=0))

def test():
    assert [list(o) for o in orbit(range(8))]==[[i^j for i in range(8)] for j in range(8)]
    for n in [8,16,32]:
        for a in [[0,4,3,7],[0,3,5,6]]:
            ranks=np.array(orbit(range(n)))[a].argsort(1)
            assert np.all((ranks[:,:,None]<ranks[:,None,:]).sum(0)==2*(1-np.eye(n)))
    z=np.zeros((2,2,8,2));z[:,0,:,0]=1;z[:,1,:,1]=1
    for v in metrics(z,np.array([0,1])).values(): np.testing.assert_allclose(v,[[.5,1,1]]*2)
    print('Offline design and metrics checks passed. No model inference performed.')

def run(args):
    import torch, transformers, datasets
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from datasets import load_dataset
    out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    data=load_dataset('stanfordnlp/sst2')
    train=data['train'];testset=data['validation']
    rng=np.random.default_rng(args.seed)
    indices=rng.choice(len(testset),args.queries,replace=False)
    clean=lambda t:' '.join(t.lower().split())
    excluded={clean(s) for s in testset['sentence']}
    pools=[[],[]]
    for j,row in enumerate(train):
        s=clean(row['sentence'])
        if s not in excluded and len(s)>12:
            pools[row['label']].append(j)
            excluded.add(s)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device=='cuda' else torch.float32
    tok=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=dtype).to(device).eval()
    tok.padding_side='left'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    labels=['A','B']
    label_ids=[tok.encode(x,add_special_tokens=False) for x in labels]
    if any(len(x)!=1 for x in label_ids):raise ValueError('Expected single-token labels for Qwen2.5.')
    meta=dict(model=args.model,revision=getattr(model.config,'_commit_hash',None),device=device,dtype=str(dtype),
              seed=args.seed,shots=args.shots,queries=args.queries,repeats=args.repeats,labels=label_ids,
              torch=torch.__version__,transformers=transformers.__version__,datasets=datasets.__version__,
              datasets_fingerprints=[train._fingerprint,testset._fingerprint],numpy=np.__version__,protocol=1,batch=args.batch)
    meta=json.loads(json.dumps(meta))
    path=out/'config.json'
    if path.exists() and json.loads(path.read_text())!=meta:raise RuntimeError('Use a fresh output folder after any configuration change.')
    path.write_text(json.dumps(meta,indent=2))
    def prompt(order,q):
        body='Classify review sentiment. A is negative and B is positive. Respond with A or B alone.\n'
        for ix in order:
            row=train[int(ix)]
            body+=row['sentence'].strip()+' => '+labels[row['label']]+'\n'
        body+=q.strip()+' =>'
        return tok.apply_chat_template([{'role':'user','content':body}],tokenize=False,add_generation_prompt=True)
    @torch.inference_mode()
    def score(prompts):
        x=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to(device)
        if x.input_ids.size(1)>model.config.max_position_embeddings:raise ValueError('Prompt too long')
        pos=(x.attention_mask.cumsum(-1)-1).clamp(min=0)
        # Only apply the final LM head to the final position.
        hidden=model.model(**x,position_ids=pos,use_cache=False).last_hidden_state[:,-1,:]
        return model.lm_head(hidden)[:,[z[0] for z in label_ids]].float().cpu().numpy()
    start=time.monotonic();values=[];ys=[]
    for no,ix in enumerate(indices):
        path=out/f'q{no:05}.npz'
        support=np.concatenate([rng.choice(p,size=args.shots//2,replace=False) for p in pools])
        orders=np.stack([orbit(rng.permutation(support)) for _ in range(args.repeats)])
        q=testset[int(ix)]
        if not path.exists():
            prompts=[prompt(v,q['sentence']) for v in orders.reshape(-1,args.shots)]
            a=np.vstack([score(prompts[j:j+args.batch]) for j in range(0,len(prompts),args.batch)]).reshape(args.repeats,8,2)
            assert np.isfinite(a).all()
            tmp=out/'partial.npz'
            np.savez(tmp,logits=a,orders=orders,index=ix,label=q['label'])
            tmp.replace(path)
        with np.load(path) as d:
            assert (d['orders']==orders).all() and d['index']==ix
            values.append(d['logits'].astype(float));ys.append(int(d['label']))
        print(no+1,'of',len(indices),'elapsed seconds',round(time.monotonic()-start,2),flush=True)
    summary(np.stack(values),np.array(ys))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',action='store_true')
    p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--out',default='results')
    p.add_argument('--queries',type=int,default=32)
    p.add_argument('--shots',type=int,default=8)
    p.add_argument('--repeats',type=int,default=4)
    p.add_argument('--seed',type=int,default=483)
    p.add_argument('--batch',type=int,default=4)
    a=p.parse_args()
    assert a.shots>=4 and a.shots%4==0 and a.repeats>=2 and a.queries>=1 and a.batch>=1
    test()
    if a.run:run(a)
