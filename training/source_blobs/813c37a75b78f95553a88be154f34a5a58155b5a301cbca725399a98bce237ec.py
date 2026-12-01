"""80B-base retry with public instruction data and mixed task rehearsal."""
import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import experiment_8 as first
from data import HUB, Questions, Tokenizer, atomic_json, file_sha256, normal, read_json
from instruction_data import pair
from sft.data import serialize, shifted
from sft.verified_rules import public_rules, check_rules

old = first.old
OUT = first.OUT
SMOLTALK = HUB/'datasets--HuggingFaceTB--smoltalk/snapshots/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa/data'
STEPS = (2420, 2730, 3020)
FRESH = [
    "Jonah has my watering schedule but the dates changed. Write him a text asking him to discard the old copy.",
    "Jonah has the only copy of my watering schedule. Write him a text asking him to hang on to it.",
    "Polly thinks our dance starts at three. It actually finishes at three. Send her the correction.",
    "My cousin wants a name for a gray kitten. Give me exactly two one-word options on separate lines.",
    "I promised Ren a dozen muffins but only baked eight. What can I text Ren?",
    "I thought Dana needed twelve paper cranes but she only needs eight. Ask if she wants me to bring the four extras.",
    "Write a reminder for the studio door. Visitors can touch the fabric samples but should leave the clay pieces alone.",
    "A friend texted 'I got the job!' Reply with one warm sentence and no question.",
]


def panel(core):
    return dict(first.review_panel(core),fresh_retry=[[q] for q in FRESH])


def rows(folder,split,seed):
    path, = sorted(folder.glob(f'{split}-*.parquet'))
    # Shuffle within deterministic blocks, avoiding a single subject or source prefix.
    rng = random.Random(seed)
    source = pq.ParquetFile(path)
    groups = list(range(source.num_row_groups))
    rng.shuffle(groups)
    for batch in source.iter_batches(row_groups=groups,batch_size=2048):
        values = batch.to_pylist()
        rng.shuffle(values)
        yield from values


def add_rows(blocked,seen, *, include_extra_dialogue=True):
    for q in FRESH:
        blocked.add(q)
    groups = first.examples(blocked,seen)
    # Public dataset splits can contain near-duplicates of examples in the inherited curriculum.
    inherited = Questions()
    def register(message):
        if normal(message) not in inherited.exact:
            inherited.add(message)
    for name in ('extra_prompts.jsonl','training_prompts.jsonl'):
        with (old.six.OUT/'candidate'/name).open() as stream:
            for line in stream:
                for msg in json.loads(line)['messages']:
                    if msg['role']=='user':
                        register(msg['content'])
    for group in groups.values():
        for item in group:
            for msg in item['messages']:
                if msg['role']=='user':
                    register(msg['content'])
    tok = Tokenizer(old.six.PIN/'tokenizer')
    # Split the small development check by source split and screen both directions.
    for split,capacity,limit in [('test',32,72),('train',1280,168)]:
        selected = []
        rule_counts = Counter()
        for row in rows(SMOLTALK/'smol-constraints',split,807):
            m = row['messages']
            if [v['role'] for v in m] != ['user','assistant']:
                continue
            q,a = [v['content'] for v in m]
            if not 5 <= len(a.split()) <= limit or len(q.split())>160:
                continue
            try:
                rules = public_rules(q)
            except ValueError:
                continue
            signature = tuple(sorted({rule['kind'] for rule in rules}))
            if rule_counts[signature] >= max(5,capacity//5) or not check_rules(a,rules):
                continue
            if len(tok.encode(a))>limit or len(tok.encode(q))>220:
                continue
            key = (normal(q),)
            if key in seen or blocked.near(q) or (split=='test' and inherited.near(q)):
                continue
            selected.append(dict(messages=m,rules=rules,source='smol-constraints/'+split))
            seen.add(key)
            if split=='test':
                blocked.add(q)
            rule_counts[signature]+=1
            if len(selected)==capacity:
                break
        if len(selected)!=capacity:
            raise ValueError(f'Only {len(selected)} {split} constraint examples')
        if split=='test':
            atomic_json(OUT/'constraint_dev.json',selected)
        else:
            groups['verified_constraints']=selected

    if not include_extra_dialogue:
        return groups
    rewrite=[]
    for row in rows(SMOLTALK/'smol-rewrite','train',809):
        m=row['messages']
        if [v['role'] for v in m]!=['system','user','assistant']:
            continue
        instruction=m[0]['content'].partition('Rewrite the input text')[2].strip()
        original,answer=m[1]['content'].strip(),m[2]['content'].strip()
        if not instruction or not 10<=len(original.split())<=110 or not 8<=len(answer.split())<=85:
            continue
        if not re.match(r'^(?:Hi|Hey|Dear|Hello)\b',original) or old.six.looping(answer):
            continue
        prompt=f'Rewrite this message {instruction}\n\n{original}'
        key=(normal(prompt),)
        if key in seen or (normal(original),) in seen or blocked.near(original) or blocked.near(prompt):
            continue
        seen.update([key,(normal(original),)])
        rewrite.append(dict(messages=pair(prompt,answer),source='smol-rewrite/train'))
        if len(rewrite)==768: break
    if len(rewrite)!=768: raise ValueError(f'Only {len(rewrite)} rewrites')
    groups['real_rewrites']=rewrite
    public=[]
    for path in sorted(old.six.SMOL.glob('train-*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            for row in batch.to_pylist():
                if row['source']!='everyday-conversations':continue
                m=row['messages'][:4]
                if [v['role'] for v in m]!=['user','assistant','user','assistant']:continue
                if any(not 1<=len(v['content'].split())<=48 for v in m):continue
                if any(old.six.looping(v['content']) for v in m[1::2]):continue
                key=tuple(normal(v['content']) for v in m[::2])
                if key in seen or any(blocked.near(v) for v in key):continue
                public.append(dict(messages=m,source=row['source']))
                seen.add(key)
                if len(public)==512:break
            if len(public)==512:break
        if len(public)==512:break
    if len(public)!=512:raise ValueError('Insufficient new dialogues')
    groups['new_dialogue']=public
    return groups


def schedule(data,tok, *, paired_batches=None, chat_groups=('verified_constraints','real_rewrites','new_dialogue'), output_dir=OUT):
    held = Questions()
    for group in read_json(output_dir/'review_panel.json').values():
        for turns in group:
            for q in turns:
                held.add(q)
    for row in read_json(output_dir/'constraint_dev.json'):
        held.add(row['messages'][0]['content'])
    paths = [old.six.OUT/'candidate'/f for f in ('training_prompts.jsonl','extra_prompts.jsonl')]
    for path in [*paths,output_dir/'extra_revision_prompts.jsonl']:
        with path.open() as stream:
            for line in stream:
                if any(held.near(q) for q in old.six.four.previous.user_turns(json.loads(line))):
                    raise ValueError('Development/review overlap in ' + path.name)
    print('Held-out review and constraint prompts screened before training',flush=True)
    base=old.schedule(data,tok)
    rng=random.Random(82120)
    extra=[]
    for key in chat_groups:
        samples=[shifted(*serialize(tok,r['messages'])) for r in data['revision_dialogue'][key]]
        rng.shuffle(samples)
        samples.sort(key=lambda x:len(x[0])//40)
        extra.extend(('chat',samples[i:i+8]) for i in range(0,len(samples),8))
    if paired_batches is not None:
        extra.extend(paired_batches(data,tok,rng))
    extra.extend(rng.sample([b for b in base if b[0]=='choices'],64))
    rng.shuffle(extra)
    start=500
    result=base[:start]
    span=len(base)-start
    for i,b in enumerate(base[start:]):
        result.append(b)
        result.extend(extra[i*len(extra)//span:(i+1)*len(extra)//span])
    if len(result)!=STEPS[-1]:raise ValueError('Incomplete mixed training schedule')
    return result


def evaluate(model,tok,dev,step,folder):
    old.drafts.evaluate(model,tok,dev,step,folder)
    checks=[]
    for example in read_json(folder.parent/'constraint_dev.json'):
        q=example['messages'][0]['content']
        reply=old.six.rollout(model,tok,[q])[-1]
        passed=reply['stop']=='turn_end' and bool(reply['content'].strip()) and check_rules(reply['content'],example['rules'])
        checks.append(dict(prompt=q,reply=reply,passed=passed))
    path=folder/f'dev_{step:04}.json'
    result=read_json(path)
    summary=result['summary']
    correct=sum(r['passed'] for r in checks)
    summary['constraint_dev_correct']=correct
    summary['macro']=.65*summary['macro']+.20*summary['format']['macro']+.15*correct/len(checks)
    result['constraint_dev']=checks
    atomic_json(path,result)
    print('Balanced development',step,'rule checks',correct,'of',len(checks),'score',summary['macro'],flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if file_sha256(old.OUT/'candidate/checkpoint/model.safetensors')!=first.BASELINE:
        raise ValueError('Reference checkpoint mismatch')
    atomic_json(OUT/'historical_scores.json',dict(panel_sha256=file_sha256(old.OUT/'panel.json'),
                models={'experiment_7':read_json(old.OUT/'comparison.json')['models']['role_transfer']}))
    atomic_json(OUT/'review_panel.json',panel(read_json(old.OUT/'panel.json')))
    old.drafts.run_trial(OUT,'experiment_8',STEPS,add_rows,schedule,evaluate,
        'Fresh 80B-base SFT. Retain prior curriculum and interleave 1280 screened rule-following examples, 768 message rewrites, 512 additional dialogues, and 64 multiple-choice rehearsal batches after update 500.',
        '65% previous composite, 20% fixed format development, 15% recognized-rule pass rate on separate SmolTalk development prompts. Select once before benchmarking.',
        after_panel=first.audit,review_panel=panel,review_baseline=old.OUT,lr_horizon=STEPS[-1])
