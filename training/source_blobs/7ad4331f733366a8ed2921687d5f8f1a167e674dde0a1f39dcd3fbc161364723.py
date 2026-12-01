"""Single 80B-base run combining the expanded recipe with first-reply practice."""
import fcntl
import random
import re
from pathlib import Path

import experiment_7_expanded as prior
from experiment_7_first_drafts import examples
from data import atomic_json, file_sha256, read_json
from sft.data import serialize, shifted

seven=prior.seven
OUT=prior.OUT.with_name('experiment-7-drafts')
CHECKPOINTS=(2300,2572)
# Development only. Requirements cover intent, speaker, and facts across several formats.
DEV=[
    ('Ask Ben whether he can cover my shift at the florist on Sunday.',[r'can you|could you|would you',r'florist',r'sunday',r'shift']),
    ('Tell Kay that I picked up her boots from the cobbler.',[r'\bi\b',r'your boots',r'cobbler']),
    ('Make a notice telling tour groups to gather by the sundial at dawn.',[r'sundial',r'dawn',r'gather|meet|assemble']),
    ('Text Pete that I will bring his camera to the play.',[r'\bi\b',r'your camera',r'play']),
    ('I want to ask my cousin to lend me a purple suitcase. Draft the request.',[r'could i borrow|can i borrow|could you lend|can you lend',r'purple',r'suitcase']),
    ('Invite the neighbors to our kite festival on Saturday in one sentence.',[r'join|invited|come to|invite',r'kite',r'saturday']),
    ('Compose a short thanks to Mina for watering my daisies.',[r'thank',r'watering',r'daisies']),
    ('Write a caption for a picture of us delivering books to the shelter.',[r'books',r'shelter',r'\bwe\b|\bour\b|delivering|delivered']),
    ('Write a label for a tin of green tea packed in November.',[r'green tea',r'november']),
    ('Send Tess a note asking if she left my hat in her van.',[r'did you|have you',r'my hat',r'your van']),
]


def add_examples(blocked,seen):
    for prompt,_ in DEV:
        blocked.add(prompt)
    return examples(blocked,seen)


def make_schedule(data,tok):
    base=prior.make_schedule(data,tok)
    groups=data['revision_dialogue']
    rng=random.Random(78231)
    extra=[]
    for key in ('first_drafts','public_chat'):
        rows=[]
        for row in groups[key]:
            m=row['messages']
            ids,mask=serialize(tok,m)
            chat=shifted(ids,mask)
            if key=='first_drafts':
                prefix,_=serialize(tok,m[:-1],generation=True)
                opts=[]
                for answer in (m[-1]['content'],row['opposite_reply']):
                    tokens,_=serialize(tok,[*m[:-1],dict(role='assistant',content=answer)])
                    if list(prefix)!=list(tokens[:len(prefix)]):
                        raise ValueError('Incorrect assistant boundary')
                    opts.append(list(tokens[len(prefix):]))
                rows.append((chat,(list(prefix),opts,0,[len(v) for v in opts])))
            else:
                rows.append(chat)
        rng.shuffle(rows)
        rows.sort(key=lambda r:len(r[0][0] if key=='first_drafts' else r[0])//48)
        for i in range(0,len(rows),8):
            chunk=rows[i:i+8]
            extra.append(('joint',tuple(zip(*chunk))) if key=='first_drafts' else ('chat',chunk))
    rng.shuffle(extra)
    result=[]
    for i,b in enumerate(base):
        result.append(b)
        result.extend(extra[i*len(extra)//len(base):(i+1)*len(extra)//len(base)])
    if len(result)!=CHECKPOINTS[-1]:
        raise ValueError('Incomplete first-draft curriculum')
    return result


def evaluate(model,tok,dev,n,folder):
    seven.six.evaluate(model,tok,dev,n,folder)
    path=folder/f'dev_{n:04}.json'
    result=read_json(path)
    responses=[]
    for prompt,rules in DEV:
        answer=seven.six.rollout(model,tok,[prompt])[-1]
        text=answer['content'].lower()
        ok=(answer.get('stop')=='turn_end' and not seven.six.looping(text) and
            all(re.search(rule,text) for rule in rules) and
            not re.search(r'the text (does|says)|you (can|should) (ask|tell)|the sign (will|says)',text))
        responses.append(dict(prompt=prompt,answer=answer,passed=bool(ok)))
    fraction=sum(r['passed'] for r in responses)/len(responses)
    s=result['summary']
    prior_score=s['macro']-int(s['passed_chat_gate'])
    s['macro']=.70*prior_score+.30*fraction
    s['draft_dev_correct']=sum(r['passed'] for r in responses)
    result['draft_dev']=responses
    atomic_json(path,result)
    print('Development: complete draft checks',n,s['draft_dev_correct'],len(responses),'combined',s['macro'],flush=True)


def run_trial(out, model_key, checkpoints, add_rows, schedule, evaluate_dev, training, selection, after_panel=None, review_panel=None, review_baseline=None, lr_horizon=None):
    child=out/'candidate'
    child.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        panel=read_json(Path(__file__).with_name('experiment_7_contrast_cases.json'))
        atomic_json(out/'panel.json',panel)
        ref=read_json(out/'historical_scores.json')
        if file_sha256(out/'panel.json')!=ref['panel_sha256']:
            raise ValueError('Comparison panel changed')
        atomic_json(out/'rubric.json',read_json(Path(__file__).with_name('experiment_7_rubric.json')))
        seven.prepare(panel,output_dir=out,additional_examples=add_rows,overrides=dict(adapter=prior.CONFIG,
            training=training, selection=selection, **({} if lr_horizon is None else {"lr_horizon_updates": lr_horizon})))
        parent=read_json(seven.six.PIN/'manifest.json')
        if (parent['step'],parent['tokens'])!=(610352,80000057344):
            raise ValueError('Wrong base')
        protocol=seven.six.four.previous
        for folder,digest in protocol.TEACHERS.items():
            if file_sha256(folder/'checkpoint/model.safetensors')!=digest:
                raise ValueError('Changed teacher')
        if file_sha256(seven.six.OUT/'candidate/checkpoint/model.safetensors')!=seven.SIX_HASH:
            raise ValueError('Changed reference model')
        seven.six.run(out,seven.six.PIN,parent['source_bundle'],out.name,seven.six.PARENT_HASH,
                      checkpoints=checkpoints,batch_schedule=schedule,evaluate_dev=evaluate_dev,
                      build_choice_loss=prior.contrast.choice_loss,build_chat_loss=protocol.chat_loss,
                      joint_update=prior.contrast.joint_update,attach_adapter=prior.attach_expanded,merge_adapter=prior.merge_expanded)
        step=read_json(child/'selection.json')['step']
        review = panel if review_panel is None else review_panel(panel)
        baseline_settings = {} if review_baseline is None else dict(baseline=review_baseline, baseline_step=read_json(review_baseline/'candidate/selection.json')['step'])
        seven.paired_outputs(review,output_dir=out,candidate_step=step,**baseline_settings)
        print('Blinded panel ready',flush=True)
        if after_panel:
            after_panel(child/'checkpoint')
        protocol.benchmark(out,None,protocol.TASKS,ifeval_inputs=protocol.STAGE_TWO/'ifeval',
                           additional_training_prompts=(seven.six.OUT/'candidate/extra_prompts.jsonl',out/'extra_revision_prompts.jsonl'))
        models=dict(ref['models'])
        models[model_key]=protocol.measured_scores(child,seven.six.ROOT/'releases/Solstice-1/huggingface/results')
        atomic_json(out/'comparison.json',dict(models=models,step=step,parent_sha256=seven.six.PARENT_HASH))


if __name__=='__main__':
    run_trial(OUT,'drafts',CHECKPOINTS,add_examples,make_schedule,evaluate,
              'Full expanded curriculum plus 160 role-paired first-draft batches and 80 Smol-SmolTalk training batches.',
              'Select on 70% existing development score and 30% first-draft checks.')
