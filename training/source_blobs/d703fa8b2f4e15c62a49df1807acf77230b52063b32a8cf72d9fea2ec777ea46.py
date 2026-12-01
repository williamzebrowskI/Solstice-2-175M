"""Experiment 8. Mix community-ranked answers into one SFT from the 80B base."""
from collections import Counter
import random
import re

import pyarrow.parquet as pq

import experiment_8_direct as direct
from data import Tokenizer, atomic_json, file_sha256, normal, read_json
from sft.data import serialize, shifted

retry = direct.retry
old = retry.old
OUT = retry.OUT
NEW_CASES = [
    ["My neighbor watered my balcony herbs for a week. Give me a thank-you text."],
    ["What's a rainy-day activity I could do with just paper?", "How would I do the first step?"],
    ["I mixed up the day of our book club. Can you help me tell the organizer?"],
    ["My cat is named Orbit. Suggest a name for her brother.", "What was my first cat called?"],
    ["I'll be at a craft fair with my niece. Give me two things to pack and why."],
    ["I just finished knitting my first scarf!", "It took three tries. What should I try making next?"],
]
TOPIC = re.compile(r"\b(friend|family|learn|language|math|number|explain|history|art|painting|craft|music|song|book|story|poem|letter|email|text|school|study|game|sport|garden|plant|food|cook|recipe|hobby|travel|trip|animal|pet|weather|planet|space|physics|movie|write|writing|grammar|translate|job|interview|career|advice|conversation|thank|practice|draw|photo|play|recommend|difference|computer|programming|python)\b", re.I)
EXCLUDE = re.compile(r"\b(?:bomb|weapon|gun|shoot|ammunition|attack|poison|kill|suicide|self.harm|abuse|drug|medical|diagnos\w*|patient|virus|pathogen|bacteri\w*|genetic|synthesi\w*|infect\w*|exploit\w*|hack\w*|malware|phishing|intrusion|sex\w*|porn\w*|password|depress\w*|terror\w*|rifle|combat|vulnerabilit\w*|blood|illegal)\b|https?://", re.I)


def panel(core):
    return dict(core, direct_holdout=direct.FRESH, everyday_unseen=NEW_CASES)


def human_dialogues(blocked, seen):
    tok = Tokenizer(old.six.PIN/'tokenizer')
    columns = ['message_id','message_tree_id','parent_id','text','lang','role','review_result',
               'deleted','synthetic','rank','labels']
    source = pq.read_table(old.six.OASST, columns=columns).to_pylist()
    by_id = {}
    for row in source:
        if row['lang'] != 'en' or row['deleted'] or row['synthetic'] or not row['review_result']:
            continue
        text = row['text'].strip()
        labels = row['labels'] or {}
        quality = dict(zip(labels.get('name',[]), labels.get('value',[])))
        if not 1 <= len(text.split()) <= 180 or EXCLUDE.search(text):
            continue
        if any(quality.get(k, 0) > 0.25 for k in ('spam','pii','not_appropriate','sexual_content','violence','hate_speech')):
            continue
        if row['role'] == 'assistant' and (row['rank'] not in (0,1) or quality.get('quality',0) < .625 or old.six.looping(text)):
            continue
        by_id[row['message_id']] = row

    rng = random.Random(83029)
    replies = [r for r in by_id.values() if r['role']=='assistant' and r['rank']==0]
    rng.shuffle(replies)
    candidates = {2: [], 4: []}
    for answer in replies:
        chain = [answer]
        while chain[0]['parent_id'] in by_id and len(chain) < 4:
            chain.insert(0, by_id[chain[0]['parent_id']])
        if len(chain) not in candidates or chain[0]['parent_id'] is not None:
            continue
        if [r['role'] for r in chain] != ['prompter','assistant'] * (len(chain)//2):
            continue
        messages = [dict(role=('user' if i%2==0 else 'assistant'),content=r['text'].strip()) for i,r in enumerate(chain)]
        if not TOPIC.search(' '.join(m['content'] for m in messages)):
            continue
        if len(serialize(tok,messages)[0]) > 448:
            continue
        candidates[len(chain)].append(dict(messages=messages, source='OpenAssistant/oasst1/train',
                                            tree_id=answer['message_tree_id'], answer_id=answer['message_id']))
    selected = []
    trees = set()
    used_prompts = {q for tup in seen for q in tup}
    # Reserve follow-up dialogues first. Each thread contributes just one example.
    for length, target in ((4,224),(2,640)):
        for row in candidates[length]:
            prompts=[m['content'] for m in row['messages'][::2]]
            keys=tuple(map(normal,prompts))
            if row['tree_id'] in trees or any(q in used_prompts for q in keys) or any(blocked.near(q) for q in prompts):
                continue
            trees.add(row['tree_id'])
            seen.add(keys)
            used_prompts.update(keys)
            selected.append(row)
            if len(selected)==target:
                break
    if len(selected) < 320:
        raise ValueError(f'Only {len(selected)} independent high-quality threads')
    return selected


def add_rows(blocked,seen):
    for turns in [*NEW_CASES,*direct.FRESH,*(item[0] for item in direct.DEV)]:
        for turn in turns:
            blocked.add(turn)
    groups = retry.add_rows(blocked,seen,include_extra_dialogue=False)
    groups['human_chat'] = human_dialogues(blocked,seen)
    counts = Counter(len(row['messages'])//2 for row in groups['human_chat'])
    print('Verified unique OpenAssistant threads by number of turns:',dict(counts),flush=True)
    return groups


def human_batches(data,tok,rng):
    encoded = []
    for row in data['revision_dialogue']['human_chat']:
        m = row['messages']
        ids,mask = serialize(tok,m)
        prefix,_ = serialize(tok,m[:-1],generation=True)
        if list(ids[:len(prefix)]) != list(prefix):
            raise ValueError('Assistant prefix mismatch')
        mask[:len(prefix)] = False
        encoded.append(shifted(ids,mask))
    samples = []
    while len(samples) < 1280:
        rng.shuffle(encoded)
        samples.extend(encoded[:1280-len(samples)])
    samples.sort(key=lambda r:len(r[0])//40)
    return [('chat',samples[i:i+8]) for i in range(0,len(samples),8)]


def schedule(data,tok):
    return retry.schedule(data,tok,paired_batches=human_batches,chat_groups=('verified_constraints',))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if file_sha256(old.OUT/'candidate/checkpoint/model.safetensors') != retry.first.BASELINE:
        raise ValueError('Experiment 7 checkpoint mismatch')
    atomic_json(OUT/'historical_scores.json', dict(panel_sha256=file_sha256(old.OUT/'panel.json'),
                models={'experiment_7':read_json(old.OUT/'comparison.json')['models']['role_transfer']}))
    atomic_json(OUT/'review_panel.json',panel(read_json(old.OUT/'panel.json')))
    old.drafts.run_trial(OUT,'experiment_8',retry.STEPS,add_rows,schedule,direct.evaluate,
        'Single SFT from the final 80B weights. Keep the existing choice, instruction and revision curriculum. Replace the 1280 additional stock dialogue and contrast examples with 1280 presentations of human-ranked OpenAssistant answers, one thread per unique example. Supervise only the final assistant reply on these rows.',
        'Use the same development criteria and three checkpoint updates as the previous round. Freeze selection before scoring the official benchmarks and blind chats.',
        review_panel=panel,review_baseline=old.OUT,lr_horizon=retry.STEPS[-1])
