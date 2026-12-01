"""Two-stage four-choice curriculum on one shared attention adapter."""
import argparse
import fcntl
import math
from pathlib import Path
import random
import shutil
import tempfile
import numpy as np
from data import HERE, PIN, REF, RUN, SEED, atomic_json, file_sha256, read_json
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from sft.data import learning_rate
from sft.lora_adapter import attach, dense_model, merged_weights
from sft.text_eval import reference_inference
from sml_v1.model import TransformerConfig, TransformerLM
from sml_v1.precision import MasterAdamW
from sml_v1.pretrain import clip_gradients
from sml_v1.tokenization import Tokenizer

ADAPTER=dict(method='lora',layers='all',targets=['attn.qkv_proj','attn.proj'],
             rank=32,alpha=64,dropout=0,trainable_token_ids=[2,3])
PARENT_HASH='54d1827529b1e0f3d20cfd3657abf9dbdc5b2cf0861c1bce7c4c9daf7f39978c'

def encoded(tok,rows):
    return [(tok.encode(r['context']),[tok.encode(' '+o) for o in r['options']],
             r['gold'],[len(o) for o in r['options']]) for r in rows]

def batches(rows,n,training):
    # Each example appears once; local length bucketing keeps complete passages intact.
    rng=random.Random(SEED)
    order=list(range(len(rows)))
    if training: rng.shuffle(order)
    blocks=[]
    for i in range(0,len(rows),n*16):
        window=sorted(order[i:i+n*16],key=lambda j:len(rows[j][0]))
        blocks.extend([window[j:j+n] for j in range(0,len(window),n)])
    if training: rng.shuffle(blocks)
    return blocks

def pack(rows):
    size=len(rows)
    choices=len(rows[0][1])
    if choices<2 or any(len(row[1])!=choices for row in rows):
        raise ValueError('Each batch must have a consistent number of alternatives')
    cut=min(len(p)-1 for p,_,_,_ in rows)//32*32
    tail_length=max(len(p)-cut+len(a)-1 for p,opts,_,_ in rows for a in opts)
    answer_length=max(len(a) for _,opts,_,_ in rows for a in opts)
    prefix=np.empty((size,cut),np.int32)
    seq=np.zeros((size*choices,math.ceil(tail_length/16)*16),np.int32)
    shape=(size*choices,math.ceil(answer_length/8)*8)
    pos=np.zeros(shape,np.int32)
    targets=np.full(shape,-1,np.int32)
    for i,(p,opts,_,_) in enumerate(rows):
        prefix[i]=p[:cut]
        tail=p[cut:]
        for j,a in enumerate(opts):
            r=choices*i+j
            tokens=tail+a[:-1]
            seq[r,:len(tokens)]=tokens
            pos[r,:len(a)]=np.arange(len(tail)-1,len(tail)+len(a)-1)
            targets[r,:len(a)]=a
    return tuple(mx.array(v) for v in (prefix,seq,pos,targets,[r[2] for r in rows]))

def token_scores(model,prefix,seq,pos,targets):
    # Each alternative of a question uses the same passage KV states.
    choices=seq.shape[0]//prefix.shape[0]
    tail=model.embed(seq)
    if prefix.shape[1]:
        head=model.embed(prefix)
        for block in model.blocks:
            head,cache=block(head)
            repeated=tuple(mx.repeat(a,choices,axis=0) for a in cache)
            tail,_=block(tail,cache=repeated)
    else:
        for block in model.blocks:
            tail,_=block(tail)
    h=tail[mx.arange(tail.shape[0])[:,None],pos]
    logits=model.embed.as_linear(model.norm(h)).astype(mx.float32)
    mask=targets>=0
    nll=nn.losses.cross_entropy(logits,mx.maximum(targets,0),reduction='none')
    return -mx.sum(mx.where(mask,nll,0.),axis=-1).reshape(-1,choices),mx.sum(mask,axis=-1).reshape(-1,choices)

def compare_reference(model,records):
    for row in records:
        p,opts,_,_=row
        x=pack([row])
        score=np.asarray(token_scores(model,*x[:4])[0])[0]
        reference=[]
        for a in opts:
            ids=mx.array([p+a[:-1]])
            logits,_=model.logits(ids)
            loss=nn.losses.cross_entropy(logits[0,len(p)-1:].astype(mx.float32),mx.array(a))
            reference.append(-loss.sum().item())
        if not np.allclose(score,reference,rtol=1.e-4,atol=3.e-4):
            raise ValueError(f'Shared prefix scoring differs: {score} {reference}')

def validation(model,opt,base,cfg,dev):
    dense=dense_model(model,opt,base,cfg)
    dense.eval()
    raw=norm=count=0
    losses=[]
    with reference_inference(dense):
        for indexes in batches(dev,4,False):
            part=[dev[j] for j in indexes]
            x=pack(part)
            scores,lens=token_scores(dense,*x[:4])
            scores,lens=np.asarray(scores),np.asarray(lens)
            if not np.isfinite(scores).all(): raise ValueError('Invalid dev score')
            for r,s,n in zip(part,scores,lens):
                gold,chars=r[2:]
                raw+=int(s.argmax()==gold)
                norm+=int((s/np.asarray(chars)).argmax()==gold)
                count+=1
                losses.append(float(-s[gold]/n[gold]))
    del dense
    mx.clear_cache()
    return dict(items=count,correct=raw,normalized_correct=norm,gold_nll=float(np.mean(losses)))

def snapshot(out,model,opt):
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path=Path(tmp)/'bundle'
        path.mkdir()
        mx.save_safetensors(str(path/'adapter.safetensors'),dict(tree_flatten(model.trainable_parameters())))
        mx.save_safetensors(str(path/'optimizer.safetensors'),dict(tree_flatten(opt.state)))
        path.rename(out)

def export(folder,model,opt,base,cfg,tok,best,tokens,stage,source,meta,plan):
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        dest=Path(tmp)/'checkpoint'
        dest.mkdir()
        mx.save_safetensors(str(dest/'model.safetensors'),merged_weights(model,opt,base))
        provenance=dict(precision='add FP32 adapter masters to exact FP32 80B base',
                        base_sha256=PARENT_HASH,stage=stage,source=source,plan_sha256=file_sha256(plan))
        atomic_json(dest/'model.safetensors.json',dict(recipe=dict(model=cfg),compute_precision='float32',
            step=best,tokens=tokens,source_step=source['step'],source_tokens=source['tokens'],
            pretraining_step=meta['step'],pretraining_tokens=meta['tokens'],sft_stage=1 if stage=='race' else 2,
            training_kind='sft',sft_contract=dict(format='opensml-grounded-sft-contract-v1',tokenizer=tok.fingerprint),
            inference_export=provenance))
        shutil.copytree(PIN/'tokenizer',dest/'tokenizer')
        files={n:dict(bytes=(dest/n).stat().st_size,sha256=file_sha256(dest/n)) for n in ('model.safetensors','model.safetensors.json')}
        atomic_json(dest/'manifest.json',dict(format='sml-benchmark-snapshot-v1',phase='SFT',step=best,
            source_bundle=f'{stage}-step-{best}',parent_step=meta['step'],tokens=tokens,files=files))
        dest.rename(folder)

def train(stage):
    folder=RUN/stage
    folder.mkdir(exist_ok=True)
    tok=Tokenizer(PIN/'tokenizer')
    meta=read_json(PIN/'model.safetensors.json')
    if (meta['step'],meta['tokens'],meta['v2_contract']['tokenizer'])!=(610352,80000057344,tok.fingerprint):
        raise ValueError('Unexpected source')
    weights=REF/'source_masters/model.safetensors'
    if file_sha256(weights)!=PARENT_HASH: raise ValueError('Base masters changed')
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(6*1024**3)
    mx.random.seed(SEED)
    cfg=meta['recipe']['model']
    base=mx.load(str(weights))
    model=TransformerLM(TransformerConfig(**cfg))
    model.load_weights([(k,v.astype(mx.bfloat16)) for k,v in base.items()],strict=True)
    count=attach(model,ADAPTER)
    source=dict(step=meta['step'],tokens=meta['tokens'],sha256=PARENT_HASH)
    if stage=='openbook':
        parent=read_json(RUN/'race/selection.json')
        adapter=RUN/'race'/f"step_{parent['step']:04}"/'adapter.safetensors'
        if file_sha256(adapter)!=parent['adapter_sha256']: raise ValueError('Stage one checkpoint changed')
        model.load_weights(str(adapter),strict=False)
        source=dict(stage='race',step=parent['step'],tokens=parent['tokens'],sha256=parent['adapter_sha256'])
    data=read_json(RUN/'data.json')[stage]
    train_rows=encoded(tok,data['train'])
    dev=encoded(tok,data['validation'])
    size,peak=(8,.00008) if stage=='race' else (12,.00005)
    steps=batches(train_rows,size,True)
    milestones=sorted({len(steps)//4,len(steps)//2,len(steps)})
    plan=dict(stage=stage,source=source,seed=SEED,batch=size,peak_lr=peak,end_lr=peak/4,
              adapter=ADAPTER,trainable_parameters=count,train=len(train_rows),dev=len(dev),updates=len(steps),
              milestones=milestones,data_sha256=file_sha256(RUN/'data.json'),code_sha256=file_sha256(Path(__file__)),
              loss='0.8 four-way CE on full answer log likelihood scaled by common square root of mean answer length; 0.2 mean gold token NLL',
              selection='highest own validation raw correct, then character-normalized correct, then lowest gold NLL, then earliest')
    plan_path=folder/'plan.json'
    if plan_path.exists() and read_json(plan_path)!=plan: raise ValueError('Run definition differs')
    atomic_json(plan_path,plan)
    optimizer=MasterAdamW(learning_rate=peak,betas=(.9,.95),eps=1e-8,weight_decay=0.)
    optimizer.init(model.trainable_parameters())
    def objective(prefix,seq,pos,targets,gold):
        s,n=token_scores(model,prefix,seq,pos,targets)
        ranking=nn.losses.cross_entropy(s/mx.sqrt(mx.mean(n.astype(mx.float32),axis=1,keepdims=True)),gold,reduction='mean')
        gold_nll=-(s/n)[mx.arange(s.shape[0]),gold].mean()
        return .8*ranking+.2*gold_nll
    backward=nn.value_and_grad(model,objective)
    def measure(n):
        path=folder/f'dev_{n:04}.json'
        if not path.exists():
            atomic_json(path,validation(model,optimizer,base,cfg,dev))
        print(stage,'dev',n,read_json(path),flush=True)
    if not (folder/'dev_0000.json').exists():
        dense=dense_model(model,optimizer,base,cfg)
        with reference_inference(dense):
            compare_reference(dense,[dev[0],dev[-1]])
        del dense
    measure(0)
    def restore(n):
        path=folder/f'step_{n:04}'
        model.load_weights(str(path/'adapter.safetensors'),strict=False)
        optimizer.state=tree_unflatten(list(mx.load(str(path/'optimizer.safetensors')).items()))
    start=0
    for n in milestones:
        if (folder/f'step_{n:04}').exists():
            restore(n)
            measure(n)
            start=n
    for i in range(start,len(steps)):
        n=i+1
        xs=pack([train_rows[j] for j in steps[i]])
        loss,grads=backward(*xs)
        grads,gn=clip_gradients(grads,1.)
        optimizer.learning_rate=learning_rate(n,len(steps),peak,peak/4,.08)
        optimizer.update(model,grads)
        mx.eval(model.trainable_parameters(),optimizer.state,loss,gn)
        if not (math.isfinite(loss.item()) and math.isfinite(gn.item())): raise ValueError('Nonfinite training update')
        if n==1 or n%32==0:
            print(f'{stage} update {n}/{len(steps)} loss={loss.item():.4f}',flush=True)
        if n in milestones:
            snapshot(folder/f'step_{n:04}',model,optimizer)
            measure(n)
    def key(n):
        d=read_json(folder/f'dev_{n:04}.json')
        return d['correct'],d['normalized_correct'],-d['gold_nll'],-n
    best=max(milestones,key=key)
    restore(best)
    # Count one passage and the four candidate continuations per training question.
    tokens=sum(len(train_rows[j][0])+sum(map(len,train_rows[j][1])) for b in steps[:best] for j in b)
    selection=dict(step=best,tokens=tokens,questions_seen=sum(map(len,steps[:best])),adapter_sha256=file_sha256(folder/f'step_{best:04}/adapter.safetensors'),dev=read_json(folder/f'dev_{best:04}.json'))
    atomic_json(folder/'selection.json',selection)
    bench=folder/'arc_challenge'
    bench.mkdir(exist_ok=True)
    if not (bench/'checkpoint').exists():
        export(bench/'checkpoint',model,optimizer,base,cfg,tok,best,tokens,stage,source,meta,plan_path)
    print('selected',stage,selection,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('race','openbook'))
    args=parser.parse_args()
    with (RUN/'.train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args.stage)
