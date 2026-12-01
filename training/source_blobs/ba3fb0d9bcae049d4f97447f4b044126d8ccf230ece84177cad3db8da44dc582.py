"""Matched 80B-base retrial with a preference for complete, current revisions."""
import fcntl
import json
import re
from pathlib import Path
from string import Formatter

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map

import experiment_7 as last
from data import Questions, atomic_json, file_sha256, read_json
from experiment_7_data import FORMS, VALUES
from instruction_train import chat_batch
from sft.data import serialize
from train import pack, token_scores

OUT = last.OUT.with_name('experiment-7-contrast')
LAST_HASH = 'bae041daa6e84fff49e02a02aa28bb24d48be54ee4e86d0cbf8e93281665f927'
WEIGHT = 0.35

# Each short answer drops a different fact while still sounding sendable.
SHORT = [
    ("Hi {person}, can we meet on {day}?", "Can we meet at {place} on {day}?"),
    ("Hey {person}, would you like to come to {event}?", "Would you like to come to {event} on {day}?"),
    ("Take {count} {object}.", "Remember to take the {object} to {place}."),
    ("Join us for {event} on {day}!", "Join us for {event} at {time}!"),
    ("{person}, the {object} are at {place}.", "Your {color} {object} are at {place}."),
    ("See you at {place} on {day}!", "On {day}, join us for {event}."),
    ("Thanks for the {object}, {person}!", "Thanks for bringing the {object} to {event}!"),
    ("Dried {food}", "Packed in {month}"),
    ("Picking up {object} on {day}", "Pickup at {place} on {day}"),
    ("Hi {person}, could you save me {count} {object}?", "Please set aside {count} {color} {object} for me."),
    ("Hi {person}, I'll be there by {time}.", "I'll be at {place} by {time}."),
    ("Fresh {food} for sale!", "Fresh produce for sale on {day}!"),
    ("{event} at {time}", "{event} at {place}"),
    ("{person}, could we pick up the {object}?", "Could we pick up the {object} on {day}?"),
    ("Please bring the {object} to {event}.", "Please bring the {color} {object}."),
    ("Pack {count} {object}.", "Pack the {object} and a bag of {food}."),
]


def pattern(template):
    parts = []
    for literal, field, _, _ in Formatter().parse(template):
        parts.append(re.escape(literal))
        if field:
            parts.append('(?P<' + field + '>' + '|'.join(map(re.escape,VALUES[field])) + ')')
    return re.compile(''.join(parts))


PATTERNS = [(pattern(reply),short) for (_,reply),short in zip(FORMS,SHORT,strict=True)]


def contrast_example(tok,messages, *, history=None):
    correct = messages[-1]['content']
    stale = messages[1]['content']
    for regex,short in PATTERNS:
        match = regex.fullmatch(correct)
        if match:
            before = regex.fullmatch(stale).groupdict()
            values = match.groupdict()
            changed, = [k for k in values if values[k]!=before[k]]
            incomplete = next(t.format(**values) for t in short if '{'+changed+'}' in t)
            break
    else:
        raise ValueError(f'Unrecognized reply: {correct}')
    if len({correct,stale,incomplete})!=3:
        raise ValueError('Duplicate candidate')
    if history is None:
        history=messages[:-1]
    prefix,_ = serialize(tok,history,generation=True)
    options=[]
    for reply in (correct,stale,incomplete):
        tokens,_=serialize(tok,[*history,dict(role='assistant',content=reply)])
        if list(tokens[:len(prefix)])!=list(prefix):
            raise ValueError('Invalid reply boundary')
        options.append(list(tokens[len(prefix):]))
    return list(prefix),options,0,[len(v) for v in options]


def choice_loss(base,cfg):
    original = last.six.four.previous.choice_loss(base,cfg)
    def objective(model,prefix,seq,pos,targets,gold,revision=False):
        if not revision:
            return original(model,prefix,seq,pos,targets,gold)
        scores,lengths=token_scores(model,prefix,seq,pos,targets)
        # Per-token likelihood keeps a short, incomplete message from winning on length alone.
        return nn.losses.cross_entropy(4*scores/lengths,gold,reduction='mean')
    return objective


def joint_update(grad_chat,grad_choices,rows,_step):
    chats,choices=rows
    supervised,first=grad_chat(*chat_batch(chats))
    ranking,second=grad_choices(*pack(choices),True)
    return supervised+WEIGHT*ranking,tree_map(lambda a,b:a+WEIGHT*b,first,second)


def main():
    child=OUT/'candidate'
    child.mkdir(parents=True,exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if file_sha256(last.OUT/'candidate/checkpoint/model.safetensors')!=LAST_HASH:
            raise ValueError('Wrong comparison checkpoint')
        data_path=last.OUT/'data.json'
        if file_sha256(data_path)!=read_json(last.OUT/'candidate/plan.json')['data_sha256']:
            raise ValueError('Changed source data')
        data=read_json(data_path)
        panel=read_json(Path(__file__).with_name('experiment_7_contrast_cases.json'))
        blocked=Questions()
        for cases in panel.values():
            if len(cases)!=10:
                raise ValueError('Incomplete blind panel')
            for turns in cases:
                for t in turns:
                    blocked.add(t)
        with (last.OUT/'candidate/training_prompts.jsonl').open() as stream:
            for line in stream:
                for t in last.six.four.previous.user_turns(json.loads(line)):
                    if blocked.near(t):
                        raise ValueError(f'Overlapping panel prompt: {t}')
        atomic_json(OUT/'panel.json',panel)
        atomic_json(OUT/'rubric.json',read_json(last.OUT/'rubric.json'))
        data['training_settings']['revision_ranking']=dict(weight=WEIGHT,score='4 times mean token log likelihood',alternatives=['correct','stale','missing fact'])
        atomic_json(OUT/'data.json',data)
        parent=read_json(last.six.PIN/'manifest.json')
        if (parent['step'],parent['tokens'])!=(610352,80000057344):
            raise ValueError('Wrong pretrained checkpoint')
        for folder,digest in last.six.four.previous.TEACHERS.items():
            if file_sha256(folder/'checkpoint/model.safetensors')!=digest:
                raise ValueError('Changed distillation teacher')
        last.six.run(OUT,last.six.PIN,parent['source_bundle'],'experiment-7-contrast',last.six.PARENT_HASH,
                     checkpoints=(last.STEP,),batch_schedule=lambda d,t:last.schedule(d,t,contrast_example),
                     evaluate_dev=last.six.evaluate,build_choice_loss=choice_loss,
                     build_chat_loss=last.six.four.previous.chat_loss,joint_update=joint_update)
        last.paired_outputs(panel,output_dir=OUT,baseline=last.OUT,baseline_step=last.STEP)
        print('Blind pairs ready',flush=True)
        protocol=last.six.four.previous
        protocol.benchmark(OUT,None,protocol.TASKS,ifeval_inputs=protocol.STAGE_TWO/'ifeval',
                           additional_training_prompts=(last.six.OUT/'candidate/extra_prompts.jsonl',last.OUT/'extra_revision_prompts.jsonl'))
        models=read_json(last.OUT/'comparison.json')['models']
        models['retry']=protocol.measured_scores(child,last.six.ROOT/'releases/Solstice-1/huggingface/results')
        atomic_json(OUT/'comparison.json',dict(models=models,step=last.STEP,parent_sha256=last.six.PARENT_HASH))


if __name__=='__main__':
    main()
