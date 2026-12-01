"""Train a new attention adapter over the frozen OpenBookQA export."""
import fcntl
import math
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from instruction_data import BRANCH, PIN, SEED, read_json, atomic_json, file_sha256
from train import ADAPTER, encoded, pack, snapshot, token_scores
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_unflatten
from sft.balanced_tasks import check
from sft.data import serialize, shifted, learning_rate
from sft.evaluate import generate
from sft.lora_adapter import attach, merged_weights
from sft.quality_gate import looping
from sft.text_checks import answer_pass
from sft.text_eval import reference_inference
from sml_v1.model import TransformerConfig, TransformerLM
from sml_v1.precision import MasterAdamW
from sml_v1.pretrain import clip_gradients
from sml_v1.tokenization import Tokenizer

FOLDER=BRANCH/'candidate'
STEPS=(100,200)


def schedule(data, tok):
    rng=random.Random(data.get("seed",SEED))
    chat=data['chat']
    groups=data.get('chat_partitions',[['answerable','missing'],['smol_constraints','verified_constraints']])
    qa,inst=([row for key in keys for row in chat[key]] for keys in groups)
    if len(qa)!=800 or len(inst)!=480:
        raise ValueError('Expected 800 and 480 chat examples for this 200-update schedule')
    rng.shuffle(qa)
    rng.shuffle(inst)
    replay=encoded(tok,data['replay']['race']+data['replay']['openbook'])
    rng.shuffle(replay)
    chronological=[]
    for group in range(40):
        for j in range(4):
            i=4*group+j
            rows=qa[5*i:5*i+5]+inst[3*i:3*i+3]
            chronological.append(('chat',[shifted(*serialize(tok,x['messages'])) for x in rows]))
        chronological.append(('choices',replay[8*group:8*group+8]))
    return chronological


def chat_batch(rows):
    width=math.ceil(max(len(x) for x,y in rows)/16)*16
    xs=np.zeros((len(rows),width),dtype=np.int32)
    ys=np.full_like(xs,-100)
    for i,(x,y) in enumerate(rows):
        xs[i,:len(x)]=x
        ys[i,:len(y)]=y
    return mx.array(xs),mx.array(ys)


def chat_loss(model,x,y):
    losses=model(x,targets=y)['token_loss']
    mask=y!=-100
    return (mx.sum(losses*mask,axis=1)/mask.sum(axis=1)).mean()


def choice_loss(model,prefix,seq,pos,targets,gold):
    scores,lens=token_scores(model,prefix,seq,pos,targets)
    rank=nn.losses.cross_entropy(scores/mx.sqrt(lens.astype(mx.float32).mean(axis=1,keepdims=True)),gold,reduction='mean')
    return .8*rank-.2*(scores/lens)[mx.arange(len(gold)),gold].mean()


def development(dense,tok,dev,step,folder=FOLDER):
    rows=[]
    dense.eval()
    with reference_inference(dense):
        for r in dev:
            reply=generate(dense,tok,r['messages'][:-1],limit=80,temperature=0)
            text=reply['text']
            clean=reply['stop_reason'] in ('turn_end','document_end') and bool(text.strip()) and not looping(text)
            match=check(text,r['checks']) if 'checks' in r else answer_pass(text,r['verification'])
            rows.append(dict(id=r['id'],kind=r['kind'],reply=reply,clean=clean,correct=bool(clean and match)))
    sizes=Counter(r['kind'] for r in rows)
    good=Counter(r['kind'] for r in rows if r['correct'])
    summary=dict(correct={k:good[k] for k in sizes},counts=dict(sizes),clean=sum(r['clean'] for r in rows),
                 macro=sum(good[k]/v for k,v in sizes.items())/len(sizes))
    atomic_json(folder/f'dev_{step:04}.json',dict(step=step,summary=summary,rows=rows))
    print('development',step,summary,flush=True)


def run(branch=BRANCH, parent=PIN, source_bundle='openbook-step-400', stage='instruction', expected_parent_hash=None,
        *, checkpoints=STEPS, batch_schedule=schedule, include_parent=False, evaluate_dev=development,
        build_choice_loss=None, build_chat_loss=None, joint_update=None,
        attach_adapter=attach, merge_adapter=merged_weights, choice_batch=pack):
    folder=branch/'candidate'
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(5*1024**3)
    manifest=read_json(parent/'manifest.json')
    if manifest['source_bundle']!=source_bundle or (expected_parent_hash and manifest['files']['model.safetensors']['sha256']!=expected_parent_hash):
        raise ValueError('Wrong parent checkpoint')
    for f,rec in manifest['files'].items():
        if file_sha256(parent/f)!=rec['sha256']: raise ValueError('Parent changed')
    meta=read_json(parent/'model.safetensors.json')
    cfg=meta['recipe']['model']
    tok=Tokenizer(parent/'tokenizer')
    data=read_json(branch/'data.json')
    seed=data.get('seed',SEED)
    mx.random.seed(seed)
    plan=dict(parent=manifest['files']['model.safetensors']['sha256'],data_sha256=file_sha256(branch/'data.json'),
              seed=seed,checkpoints=STEPS,updates=200,batch=8,peak_lr=.00015,end_lr=.000035,
              selection='maximum macro clean correctness over held-out answerable, missing, and instruction groups; ties by clean completions then earlier step',
              training='new rank-32 attention and tied chat token adapter on OpenBookQA update 400; assistant-only conversation loss and original native four-choice replay',
              counts=dict(grounded=800,instructions=480,choice_replay=320),adapter=ADAPTER)
    plan.update(data.get('training_settings',{}))
    plan['checkpoints']=list(checkpoints)
    plan['updates']=checkpoints[-1]
    if (folder/'plan.json').exists() and read_json(folder/'plan.json')!=plan: raise ValueError('Changed plan')
    atomic_json(folder/'plan.json',plan)
    base=mx.load(str(parent/'model.safetensors'))
    fraction=plan.get('export_update_fraction',1.)
    if not 0 < fraction <= 1:
        raise ValueError('Invalid weight update fraction')
    model=TransformerLM(TransformerConfig(**cfg))
    model.load_weights([(k,v.astype(mx.bfloat16)) for k,v in base.items()],strict=True)
    attach_adapter(model,plan['adapter'])
    opt=MasterAdamW(learning_rate=plan['peak_lr'],betas=(.9,.95),eps=1e-8,weight_decay=0.)
    opt.init(model.trainable_parameters())
    steps=batch_schedule(data,tok)
    if len(steps)!=plan['updates']:
        raise ValueError('Batch schedule does not match planned updates')
    lr_horizon = plan.get('lr_horizon_updates',len(steps))
    if lr_horizon < len(steps):
        raise ValueError('Learning-rate horizon ends before the final update')
    totals=[0]
    for kind,rows in steps:
        chat_rows, choice_rows = rows if kind=='joint' else ((rows,[]) if kind=='chat' else ([],rows))
        total = sum(len(x)+1 for x,y in chat_rows)
        total += sum(len(p)+sum(map(len,opts)) for p,opts,g,c in choice_rows)
        totals.append(totals[-1]+total)
    def restore(n):
        bundle=folder/f'step_{n:04}'
        model.load_weights(str(bundle/'adapter.safetensors'),strict=False)
        opt.state=tree_unflatten(list(mx.load(str(bundle/'optimizer.safetensors')).items()))
    def evaluation_weights():
        weights=merge_adapter(model,opt,base)
        if fraction!=1.:
            weights={k:base[k]+fraction*(v-base[k]) if v is not base[k] else v for k,v in weights.items()}
        return weights
    def measure(n):
        if not (folder/f'dev_{n:04}.json').exists():
            dense=TransformerLM(TransformerConfig(**cfg))
            dense.load_weights(list(evaluation_weights().items()),strict=True)
            mx.eval(dense.parameters())
            evaluate_dev(dense,tok,data['dev'],n,folder)
            del dense
            mx.clear_cache()
    measure(0)
    start=0
    for n in checkpoints:
        if (folder/f'step_{n:04}').exists():
            restore(n); measure(n); start=n
    answer_loss = build_chat_loss(base,cfg) if build_chat_loss is not None else chat_loss
    def chat_objective(x,y):
        return answer_loss(model,x,y)
    ranking_loss = build_choice_loss(base,cfg) if build_choice_loss is not None else choice_loss
    def choice_objective(*choice_inputs):
        return ranking_loss(model,*choice_inputs)
    grad_chat=nn.value_and_grad(model,chat_objective)
    grad_choices=nn.value_and_grad(model,choice_objective)
    for i in range(start,len(steps)):
        n=i+1
        kind,rows=steps[i]
        if kind=='chat': loss,g=grad_chat(*chat_batch(rows))
        elif kind=='choices': loss,g=grad_choices(*choice_batch(rows))
        elif kind=='joint' and joint_update is not None:
            loss,g=joint_update(grad_chat,grad_choices,rows,n)
        else:
            raise ValueError(f'Unsupported update type {kind}')
        g,gn=clip_gradients(g,1.)
        opt.learning_rate=learning_rate(n,lr_horizon,plan['peak_lr'],plan['end_lr'],.08)
        opt.update(model,g)
        mx.eval(loss,gn,opt.state,model.trainable_parameters())
        if not math.isfinite(loss.item()) or not math.isfinite(gn.item()): raise ValueError('Nonfinite update')
        if n==1 or n%20==0: print('update',n,kind,'loss',round(loss.item(),4),flush=True)
        if n in checkpoints:
            snapshot(folder/f'step_{n:04}',model,opt)
            measure(n)
    def key(n):
        d=read_json(folder/f'dev_{n:04}.json')['summary']
        if plan.get('development_metric')=='correct_count':
            return sum(d['correct'].values()),d['clean'],-n
        return d['macro'],d['clean'],-n
    n=max((0,*checkpoints) if include_parent else checkpoints,key=key)
    pin=folder/'checkpoint'
    if n==0:
        if not pin.exists():
            pin.symlink_to(parent.resolve(),target_is_directory=True)
        if pin.resolve()!=parent.resolve():
            raise ValueError('Saved checkpoint differs from selected parent')
        atomic_json(folder/'selection.json',dict(step=0,checkpoint_step=manifest['step'],
                    dev=read_json(folder/'dev_0000.json')['summary'],model_sha256=plan['parent']))
        print('selected parent',flush=True)
        return
    restore(n)
    if not pin.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            dest=Path(tmp)/'checkpoint'
            dest.mkdir()
            mx.save_safetensors(str(dest/'model.safetensors'),evaluation_weights())
            prov=dict(stage='grounded_instruction' if stage=='instruction' else stage,parent_sha256=plan['parent'],parent_stage=source_bundle,
                      precision='FP32 OpenBookQA export plus FP32 adapter masters' if stage=='instruction' else 'FP32 parent export plus FP32 adapter masters',plan_sha256=file_sha256(folder/'plan.json'))
            if fraction!=1.:
                prov['update_fraction']=fraction
            if manifest['phase']=='pretraining':
                inherited=dict(recipe=dict(model=cfg),compute_precision='float32',pretraining_step=meta['step'],
                               pretraining_tokens=meta['tokens'],training_kind='sft',sft_stage=0,
                               sft_contract=dict(format='opensml-grounded-sft-contract-v1',tokenizer=tok.fingerprint))
            else:
                inherited=meta
            atomic_json(dest/'model.safetensors.json',dict(inherited,step=n,tokens=totals[n],source_step=meta['step'],
                         source_tokens=meta['tokens'],sft_stage=inherited['sft_stage']+1,inference_export=prov))
            shutil.copytree(parent/'tokenizer',dest/'tokenizer')
            files={f:dict(bytes=(dest/f).stat().st_size,sha256=file_sha256(dest/f)) for f in manifest['files']}
            atomic_json(dest/'manifest.json',dict(format=manifest['format'],phase='SFT',step=n,source_bundle=f'{stage}-step-{n}',
                        parent_step=inherited['pretraining_step'],tokens=totals[n],files=files))
            dest.rename(pin)
    assert read_json(pin/'manifest.json')['step']==n
    atomic_json(folder/'selection.json',dict(step=n,dev=read_json(folder/f'dev_{n:04}.json')['summary'],model_sha256=file_sha256(pin/'model.safetensors')))
    print('selected',n,flush=True)


if __name__=='__main__':
    FOLDER.mkdir(exist_ok=True)
    with (FOLDER/'.train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
