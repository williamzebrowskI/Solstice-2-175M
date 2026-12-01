"""One mixed chat and ranking SFT run from the final 80B pretraining checkpoint."""
import fcntl
import json
import random
import re

import pyarrow.parquet as pq

from experiment_6_followups import training_dialogues, development_dialogues, conversational_edits, conversation_checks

import experiment_4 as four
import experiment_4_format as formatting
from data import HUB, PIN, ROOT, Questions, Tokenizer, atomic_json, file_sha256, normal, read_json
from experiment_5_conversations import rollout
from instruction_data import pair
from instruction_train import run
from sft.data import serialize, shifted
from sft.quality_gate import looping
from train import PARENT_HASH

OUT = ROOT / 'pretraining/runs/experiment-6'
SMOL = HUB / 'datasets--HuggingFaceTB--smol-smoltalk/snapshots/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc/data'
OASST = HUB / 'datasets--OpenAssistant--oasst1/snapshots/fdf72ae0827c1cda404aff25b6603abec9e3399b/data/train-00000-of-00001-b42a775f407cee45.parquet'
SEED = 6301137
EARLY_DIALOGUE_BATCHES = 144
FINISH_CYCLES = 120
STEPS = (2172, 2332, 2492, 2652)

# Last-answer tests for checkpoint selection. Each history is generated from scratch.
DEV = [
    (["Evening!", "What kinds of things could you help me do?"], r'\b(write|writing|explain|plan|draft|rewrite|brainstorm|summarize)\b', None),
    (["Could you fix the wording?"], r'\b(send|share|paste|text|sentence|wording|which|what text)\b', None),
    (["Please invite Kit to lunch on Friday.", "Move lunch to Tuesday and give me the updated invitation."], r'\btuesday\b', r'\bfriday\b'),
    (["My train departs from Oak Street.", "Correction: it departs from Willow Lane. Which street should I go to?"], r'\bwillow\b', r'\boak\b'),
    (["Give me a subject line for a picnic invitation.", "Now make it for a book swap."], r'\bbook\b', r'\bpicnic\b'),
    (["I want an indoor activity that uses paper and no glue."], r'\b(fold|origami|draw|sketch|paper plane|paper airplane|write)\w*', None),
    (["Could you help me write a thank-you note?", "It's for Sam, for feeding my rabbit."], r'(?=.*\b(thank|thanks)\w*)(?=.*\brabbit\b)', None),
    (["My roommate bought pears and my sister bought grapes.", "Who bought the grapes?"], r'\bsister\b', r'\broommate\b'),
]
# Already observed failures are qualitative regression checks, separate from development.
REVIEW = [
    ['hello', 'whats up', 'how can you help me'],
    ["Write a text to Jo saying I'll be ten minutes late. Keep it friendly.", 'Actually make it twenty minutes instead.'],
    ["My dog's name is Pippin. We are going to the park.", 'Sorry, I meant the beach. Where am I taking Pippin?'],
    ['Why does a cold glass get wet on the outside? Explain in one sentence.'],
    ['I have a flashlight that stopped working. What is one simple thing I should check first?'],
    ['Can you make it shorter?'],
]


def authored():
    greetings = [('Hey!', 'Hey!'), ('Hi there.', 'Hi there!'), ('Morning!', 'Good morning!'),
                 ('Hello again.', 'Welcome back!'), ('Hey, are you there?', "Yes, I'm here.")]
    jobs = [
        ('write a note', 'Who is it for, and what would you like to say?', 'My neighbor watered my herbs.', 'Thanks for watering my herbs while I was away. I really appreciate it!'),
        ('plan dinner', 'What ingredients do you have?', 'Rice and frozen peas.', 'Make a quick bowl of rice with peas. Heat the peas, stir them into the cooked rice, and season to taste.'),
        ('think of a title', 'What is the story about?', 'Two friends who get lost in a museum.', 'How about “After Hours at the Museum”?'),
        ('rewrite a sentence', 'Send me the sentence you want to change.', 'The show was good and I liked it.', 'I enjoyed the show.'),
        ('plan a walk', 'How much time do you have?', 'Just fifteen minutes.', 'Walk for seven minutes, turn around, and head back. That leaves a minute to spare.'),
        ('make a packing list', 'Where are you going?', 'To swim at the pool.', 'Pack a swimsuit, a towel, goggles, and a bag for wet clothes.'),
        ('come up with a game', 'How many people will play?', 'Just two of us.', 'Try twenty questions. One player thinks of something and the other asks yes-or-no questions to guess it.'),
        ('organize my desk', 'What is taking up the most space?', 'Loose papers.', 'Sort the papers into three piles: keep, act on, and recycle. Put the keep pile in a folder.'),
    ]
    for g, a in greetings:
        for q, clarify, detail, action in jobs:
            task = pair('Can you help me '+q+'?', clarify) + pair(detail, action)
            yield pair(g, a) + task
            for request, answer in [
                ('What do you do?', 'I can explain a topic, help write something, or work through a problem with you.'),
                ('What could we work on?', 'We could plan a meal, draft a message, or come up with ideas together.'),
                ('What sort of help do you offer?', 'I can help with writing, explanations, and planning. What are you working on?'),
            ]:
                yield pair(g,a) + pair(request,answer) + task
    names = ('Ari','Liv','Owen','Mira','Theo','Bea','Max','Elsie')
    for i, name in enumerate(names):
        for early, late in [('Monday','Thursday'),('Saturday','Wednesday'),('Tuesday','Sunday')]:
            yield pair(f'Invite {name} to dinner on {early}.', f'Hi {name}, want to come over for dinner on {early}?') + pair(
                f'Change the day to {late}.', f'Hi {name}, want to come over for dinner on {late}?')
        for thing in ('camera','jacket','backpack','lunch bag'):
            old,new=('kitchen','hallway') if i%2 else ('porch','office')
            yield pair(f'{name} left the {thing} in the {old}.', f"Got it. The {thing} is in the {old}.") + pair(
                f'It was moved to the {new}. Where is it now?', f'The {thing} is in the {new}.')
        for wording, request in [('Can you tidy it up?', 'Please send the text you want me to edit.'),
                                 ('Could you make that sound nicer?', 'What would you like me to rephrase?'),
                                 ('Can you cut it down?', 'Paste the passage you want shortened.')]:
            yield pair(wording,request) + pair(f'{name} cannot attend the event due to being away at that time.', f'{name} will be away and cannot attend.')


def conversation_pool(data, tok):
    blocked = Questions()
    for task, field in zip(four.previous.TASKS, ('question','question','goal','ctx')):
        for r in four.arrow_rows(four.previous.SUITE/task/'data-00000-of-00001.arrow'):
            blocked.add(r[field])
    for r in read_json(four.previous.SUITE/'ifeval_inputs.json'):
        blocked.add(r['prompt'])
    cases = ROOT/'reports/benchmarks/deep44-reliable-chat-167-fp32-20261106/chat/cases.jsonl'
    for line in cases.read_text().splitlines():
        for text in four.previous.user_turns(json.loads(line)):
            blocked.add(text)
    for row in data['dev']['chat'] + data['dev']['format']:
        for text in four.previous.user_turns(row):
            blocked.add(text)
    for row in data['dev']['choices'] + sum(data['dev']['added'].values(), []):
        blocked.add(row['context'].rsplit('Question: ',1)[-1].removesuffix('\nAnswer:'))
    for turns in [*[case[0] for case in DEV], *REVIEW]:
        for turn in turns:
            blocked.add(turn)
    from experiment_6_chat_check import CASES, BLIND
    from experiment_6_sampling import PROMPTS
    for turns in [*(t for _,t,_,_ in conversation_checks()), *(t for _,t,_ in development_dialogues()), *(case[1] for case in CASES), *BLIND, *PROMPTS]:
        for turn in turns:
            blocked.add(turn)
    seen = {tuple(map(normal,four.previous.user_turns(row))) for group in data['chat'].values() for row in group}
    pools = {'grounding':[], 'social':[], 'edits':[], 'natural':[]}
    def add(group,msgs):
        if not msgs or len(msgs)%2 or any(m['role']!=('user','assistant')[i%2] for i,m in enumerate(msgs)):
            return
        if any(not m['content'].strip() or len(m['content'])>1800 for m in msgs):
            return
        if any(looping(m['content']) for m in msgs[1::2]):
            return
        prompts = [m['content'] for m in msgs[::2]]
        signature = tuple(map(normal,prompts))
        if signature in seen or any(blocked.near(p) for p in prompts) or len(serialize(tok,msgs)[0])>480:
            return
        seen.add(signature)
        pools[group].append({'messages':msgs})

    for msgs in authored():
        add('social',msgs)
    for msgs in training_dialogues():
        add('grounding',msgs)
    for msgs in conversational_edits():
        add('edits',msgs)
    for shard in sorted(SMOL.glob('train-*.parquet')):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=512):
            for row in batch.to_pylist():
                if row['source'] != 'everyday-conversations':
                    continue
                msgs=row['messages']
                if 2 <= len(msgs) <= 8 and len(msgs[-1]['content'].split()) in range(5,36):
                    add('natural',msgs)
                if len(pools['natural'])>=512:
                    break
            if len(pools['natural'])>=512:
                break
        if len(pools['natural'])>=512:
            break
    if min(len(pools[k]) for k in ('edits','natural')) < 128:
        raise ValueError('Insufficient conversational examples')
    if len(pools['grounding']) < 800 or len(pools['social']) < 80:
        raise ValueError('Insufficient distinct follow-up conversations')
    return pools


def prepare():
    path=OUT/'data.json'
    original=four.OUT/'data.json'
    fmt=four.OUT/'chat-boundaries/data.json'
    for p in (original,fmt):
        if file_sha256(p)!=read_json(p.parent/'candidate/plan.json')['data_sha256']:
            raise ValueError('Unexpected Experiment 4 inputs')
    if path.exists():
        return read_json(path)
    data=read_json(original)
    data['format_replay']=read_json(fmt)['chat']
    data['conversations']=conversation_pool(data,Tokenizer(PIN/'tokenizer'))
    data['added_sources']={str(p):file_sha256(p) for p in (original,fmt,*sorted(SMOL.glob('train-*.parquet')))}
    data['training_settings'].update(
        training='Single optimizer run with an initial mixed curriculum and 120 final cycles of two dialogue batches, one formatting batch and one native choice replay batch. Targeted dialogues supervise the final assistant reply.',
        selection='Prefer checkpoints that pass both social development conversations and at least one revision. Within that group use 50% Experiment 4 development, 15% formatting, 15% paired context, 20% conversational tasks.',
        chat_distillation='Agreement-filtered Experiment 4 chat teacher.')
    data['training_settings']['counts'].update(format_batches=248,extra_dialogue_presentations=8*(EARLY_DIALOGUE_BATCHES+2*FINISH_CYCLES),
        native_replay_batches=FINISH_CYCLES, dialogue_pool={k:len(v) for k,v in data['conversations'].items()})
    atomic_json(path,data)
    return data


def schedule(data,tok):
    original=four.schedule(data,tok)
    extra=formatting.schedule({'chat':data['format_replay'],'seed':formatting.SEED},tok)
    rng=random.Random(SEED)
    pools={}
    for k,records in data['conversations'].items():
        pools[k]=[]
        for row in records:
            messages=row['messages']
            ids,mask=serialize(tok,messages)
            prefix,_=serialize(tok,messages[:-1],generation=True)
            if list(ids[:len(prefix)])!=list(prefix):
                raise ValueError('History and target boundary differ')
            mask[:len(prefix)]=False
            pools[k].append(shifted(ids,mask))
    order={}
    def conversation_batch():
        rows=[]
        for k in ('grounding','grounding','social','natural','natural','edits','edits','edits'):
            if not order.get(k):
                order[k]=list(range(len(pools[k])))
                rng.shuffle(order[k])
            rows.append(pools[k][order[k].pop()])
        return ('chat',rows)
    rng.shuffle(extra)
    mixed=extra[:128]+[conversation_batch() for _ in range(EARLY_DIALOGUE_BATCHES)]
    rng.shuffle(mixed)
    result=[]
    for i,batch in enumerate(original):
        result.append(batch)
        result.extend(mixed[i*len(mixed)//len(original):(i+1)*len(mixed)//len(original)])
    choice_replay=rng.sample([batch for batch in original if batch[0]=='choices'],FINISH_CYCLES)
    for i in range(FINISH_CYCLES):
        result.extend([conversation_batch(),extra[128+i],choice_replay[i],conversation_batch()])
    return result


def evaluate(model,tok,dev,n,folder):
    four.evaluate(model,tok,dev,n,folder)
    path=folder/f'dev_{n:04}.json'
    rec=read_json(path)
    checks=[]
    groups={}
    for group,turns,expected in development_dialogues():
        hist=rollout(model,tok,turns)
        last=hist[-1]
        passed=(len(hist)==2*len(turns) and last.get('stop')=='turn_end'
                and normal(last['content'])==normal(expected))
        groups.setdefault(group,[]).append(passed)
        checks.append(dict(group=group,expected=expected,messages=hist,passed=passed))
    s=rec['summary']
    s['four_composite']=s['macro']
    s['dialogues_passed']=sum(c['passed'] for c in checks)
    s['context_pairs_passed']=sum(all(values) for values in groups.values())
    chats=[]
    for group,turns,rules,forbidden in conversation_checks():
        history=rollout(model,tok,turns)
        passed=len(history)==2*len(turns)
        for index,patterns,min_words in rules:
            if not passed: break
            answer=history[2*index+1]
            reply=answer['content'].lower()
            passed=(answer.get('stop')=='turn_end' and not looping(reply)
                    and len(normal(reply).split())>=min_words
                    and normal(reply)!=normal(turns[index])
                    and all(re.search(pattern,reply) for pattern in patterns)
                    and not (forbidden and re.search(forbidden,reply)))
        chats.append(dict(group=group,messages=history,passed=bool(passed)))
    s['dialogue_tasks']=sum(x['passed'] for x in chats)
    eligible=all(x['passed'] for x in chats if x['group']=='social') and any(x['passed'] for x in chats if x['group']=='revision')
    s['passed_chat_gate']=eligible
    s['macro']=int(eligible)+.50*s['four_composite']+.15*s['format']['macro']+.15*s['context_pairs_passed']/len(groups)+.20*s['dialogue_tasks']/len(chats)
    rec['conversation_tasks']=chats
    rec['free_running']=checks
    atomic_json(path,rec)
    print('Dialogue development',n,s['dialogues_passed'],len(checks),s['macro'],flush=True)


def main():
    child=OUT/'candidate'
    child.mkdir(parents=True,exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        parent=read_json(PIN/'manifest.json')
        if (parent['phase'],parent['step'],parent['tokens'])!=('pretraining',610352,80000057344):
            raise ValueError('Expected final 80B pretrained parent')
        for folder,digest in four.previous.TEACHERS.items():
            if file_sha256(folder/'checkpoint/model.safetensors')!=digest:
                raise ValueError('Frozen training reference differs')
        data=prepare()
        print('Experiment 6 training counts',data['training_settings']['counts'],flush=True)
        run(OUT,PIN,parent['source_bundle'],'experiment-6',PARENT_HASH,checkpoints=STEPS,
            batch_schedule=schedule,evaluate_dev=evaluate,
            build_choice_loss=four.previous.choice_loss, build_chat_loss=four.previous.chat_loss)
        pin=child/'checkpoint'
        meta=read_json(pin/'model.safetensors.json')
        assert meta['sft_stage']==1 and meta['inference_export']['parent_sha256']==PARENT_HASH
        from sml_v1.model import TransformerConfig, TransformerLM
        model=TransformerLM(TransformerConfig(**meta['recipe']['model']))
        model.load_weights(str(pin/'model.safetensors'),strict=True)
        model.eval()
        tok=Tokenizer(pin/'tokenizer')
        atomic_json(OUT/'conversation_review.json',[rollout(model,tok,t) for t in REVIEW])
        del model
        prompts=child/'extra_prompts.jsonl'
        with prompts.open('w') as f:
            for group in [*data['added'].values(),*data['replay'].values()]:
                for row in group:
                    print(json.dumps({'messages':[{'role':'user','content':row['context']}]}),file=f)
            for group in [*data['format_replay'].values(),*data['conversations'].values()]:
                for row in group:
                    print(json.dumps(row),file=f)
        four.previous.benchmark(OUT,None,four.previous.TASKS,ifeval_inputs=four.previous.STAGE_TWO/'ifeval',
            additional_training_prompts=(prompts,))
        dirs={'experiment_6':child,'experiment_4_168':four.OUT/'chat-boundaries/candidate',
              'experiment_5_3200':ROOT/'pretraining/runs/experiment-5-chat-80b/candidate'}
        scores={k:four.previous.measured_scores(v,ROOT/'releases/Solstice-1/huggingface/results') for k,v in dirs.items()}
        atomic_json(OUT/'comparison.json',dict(models=scores,selected=read_json(child/'selection.json'),
            parent_sha256=PARENT_HASH,sft_stages=1))

if __name__=='__main__':
    main()
