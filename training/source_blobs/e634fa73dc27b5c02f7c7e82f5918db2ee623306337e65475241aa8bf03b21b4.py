"""Fresh 80B SFT with feed-forward adapters and correction practice on incomplete first drafts."""
import fcntl
import random
from pathlib import Path

import experiment_7 as seven
import experiment_7_contrast as contrast
import mlx.core as mx
from mlx.utils import tree_flatten

from data import atomic_json, file_sha256, read_json
from sft.data import serialize, shifted
from sft.lora_adapter import LoRALinear, attach, merged_weights
from train import ADAPTER

OUT = seven.six.OUT.with_name('experiment-7-expanded')
FFN = ('gate_up','down')
CONFIG = {**ADAPTER,'targets':[*ADAPTER['targets'],'ffn.gate_up','ffn.down'],'ffn_rank':16,'ffn_alpha':32}


def attach_expanded(model,config):
    if config!=CONFIG:
        raise ValueError('Unexpected adapter configuration')
    count=attach(model,ADAPTER)
    for block in model.blocks:
        for name in FFN:
            projection=getattr(block.ffn,name)
            layer=LoRALinear(projection,config['ffn_rank'],config['ffn_alpha'])
            setattr(block.ffn,name,layer)
            count+=layer.lora_a.size+layer.lora_b.size
    if sum(a.size for _,a in tree_flatten(model.trainable_parameters()))!=count:
        raise ValueError('Unexpected trainable parameters')
    print('Trainable parameters:',count,flush=True)
    return count


def merge_expanded(model,opt,base):
    weights=merged_weights(model,opt,base)
    masters=dict(tree_flatten(opt.state))
    for i,block in enumerate(model.blocks):
        for name in FFN:
            prefix=f'blocks.{i}.ffn.{name}'
            layer=getattr(block.ffn,name)
            a=masters[prefix+'.lora_a.master']
            b=masters[prefix+'.lora_b.master']
            weights[prefix+'.weight']=base[prefix+'.weight']+layer.scale*(a@b).T
    mx.eval(weights)
    return weights


def make_schedule(data,tok):
    original=seven.six.schedule(data,tok)[:seven.BASE_STEP]
    records=data['revision_dialogue']['paired_revisions']
    rng=random.Random(91236)
    corrupted=set(rng.sample(range(len(records)),len(records)//2))
    batches=[]
    examples=[]
    for idx,row in enumerate(records):
        msgs=row['messages']
        history=list(msgs[:-1])
        if idx in corrupted:
            # Keep an actual sentence, but drop a fact the final revision still needs.
            for pattern,forms in contrast.PATTERNS:
                match=pattern.fullmatch(history[1]['content'])
                if match:
                    updated=pattern.fullmatch(msgs[-1]['content']).groupdict()
                    values=match.groupdict()
                    changed,=[k for k in values if values[k]!=updated[k]]
                    short=next(t for t in forms if '{'+changed+'}' in t)
                    history[1]=dict(role='assistant',content=short.format(**values))
                    break
            else:
                raise ValueError('Unknown draft type')
        ids,mask=serialize(tok,[*history,msgs[-1]])
        if idx in corrupted:
            prefix,_=serialize(tok,history,generation=True)
            if list(ids[:len(prefix)])!=list(prefix):
                raise ValueError('Invalid assistant boundary')
            mask[:len(prefix)]=False
        examples.append((shifted(ids,mask),contrast.contrast_example(tok,msgs,history=history)))
    rng=random.Random(73722)
    rng.shuffle(examples)
    examples.sort(key=lambda row:len(row[0][0])//48)
    for i in range(0,len(examples),8):
        batches.append(('joint',tuple(zip(*examples[i:i+8]))))
    rng.shuffle(batches)
    schedule=[]
    for i,batch in enumerate(original):
        schedule.append(batch)
        schedule.extend(batches[i*len(batches)//len(original):(i+1)*len(batches)//len(original)])
    if len(schedule)!=seven.STEP or len(corrupted)!=640:
        raise ValueError('Incomplete curriculum')
    return schedule


def main():
    child=OUT/'candidate'
    child.mkdir(parents=True,exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=Path(__file__).with_name('experiment_7_contrast_cases.json')
        panel=read_json(source)
        atomic_json(OUT/'panel.json',panel)
        ref=read_json(OUT/'historical_scores.json')
        if file_sha256(OUT/'panel.json')!=ref['panel_sha256']:
            raise ValueError('Panel differs from historical comparison')
        atomic_json(OUT/'rubric.json',read_json(Path(__file__).with_name('experiment_7_rubric.json')))
        seven.prepare(panel,output_dir=OUT,overrides=dict(adapter=CONFIG,
            revision_objective='Full-answer loss and contrastive ranking. 640 of 1280 examples have an incomplete first draft; supervise only its corrected reply.',
            selection='Fixed at update 2332 before benchmarking.'))
        parent=read_json(seven.six.PIN/'manifest.json')
        if (parent['step'],parent['tokens'])!=(610352,80000057344):
            raise ValueError('Wrong 80B checkpoint')
        if file_sha256(seven.six.OUT/'candidate/checkpoint/model.safetensors')!=seven.SIX_HASH:
            raise ValueError('Changed Experiment 6')
        protocol=seven.six.four.previous
        for folder,digest in protocol.TEACHERS.items():
            if file_sha256(folder/'checkpoint/model.safetensors')!=digest:
                raise ValueError('Changed teacher')
        seven.six.run(OUT,seven.six.PIN,parent['source_bundle'],'experiment-7-expanded',seven.six.PARENT_HASH,
                      checkpoints=(seven.STEP,),batch_schedule=make_schedule,evaluate_dev=seven.six.evaluate,
                      build_choice_loss=contrast.choice_loss,build_chat_loss=protocol.chat_loss,
                      joint_update=contrast.joint_update,attach_adapter=attach_expanded,merge_adapter=merge_expanded)
        seven.paired_outputs(panel,output_dir=OUT)
        print('Blind conversations ready',flush=True)
        protocol.benchmark(OUT,None,protocol.TASKS,ifeval_inputs=protocol.STAGE_TWO/'ifeval',
                           additional_training_prompts=(seven.six.OUT/'candidate/extra_prompts.jsonl',OUT/'extra_revision_prompts.jsonl'))
        models=dict(ref['models'])
        models['expanded']=protocol.measured_scores(child,seven.six.ROOT/'releases/Solstice-1/huggingface/results')
        atomic_json(OUT/'comparison.json',dict(models=models,step=seven.STEP,parent_sha256=seven.six.PARENT_HASH))


if __name__=='__main__':
    main()
