"""Freeze a short grounded-chat curriculum and independent development prompts."""
import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
from data import ROOT, RUN, Questions, atomic_json, file_sha256, normal, read_json
from sft.balanced_tasks import check, panel
from sft.data import serialize
from sft.text_checks import answer_pass
from sml_v1.tokenization import Tokenizer

BRANCH = RUN / 'instruction_branch'
PIN = RUN / 'openbook/arc_challenge/checkpoint'
SEED = 21047
MISSING = ['The passage does not say.', 'Not stated.', 'The text does not provide that information.']


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def pair(prompt, answer):
    return [dict(role='user', content=prompt), dict(role='assistant', content=answer)]


def qa_prompt(passage, question, variant):
    return (
        f'Passage: {passage}\n\nQuestion: {question}',
        f'{passage}\n\nUsing the passage, answer briefly. {question}',
        f'Answer from the text. If it does not say, say so.\n\n{passage}\n\n{question}',
        f'{question}\n\nUse this excerpt for your answer:\n{passage}',
    )[variant]


def make():
    tok = Tokenizer(PIN/'tokenizer')
    rng = random.Random(SEED)
    suite = ROOT/'pretraining/data/benchmark_inputs_20261102'
    protected = Questions()
    for task, field in [('arc_easy','question'), ('arc_challenge','question'), ('piqa','goal')]:
        with pa.memory_map(str(suite/task/'data-00000-of-00001.arrow')) as stream:
            for batch in pa.ipc.open_stream(stream):
                for text in batch.column(field).to_pylist():
                    protected.add(text)
    for row in read_json(suite/'ifeval_inputs.json'):
        protected.add(row['prompt'])
    for row in lines(ROOT/'reports/benchmarks/deep44-reliable-chat-167-fp32-20261106/chat/cases.jsonl'):
        for msg in row['messages']:
            if msg['role']=='user':
                protected.add(msg['content'])
    dev = []
    val_arrow = next((ROOT/'pretraining/data/.sft_hf_cache/rajpurkar___squad_v2').rglob('squad_v2-validation.arrow'))
    with pa.memory_map(str(val_arrow)) as stream:
        source = pa.ipc.open_stream(stream).read_all().to_pylist()
    rng.shuffle(source)
    titles, passages = set(), set()
    counts = Counter()
    for row in source:
        yes = bool(row['answers']['text'])
        kind = 'answerable' if yes else 'missing'
        text, question = row['context'], row['question']
        if counts[kind]>=32 or normal(text) in passages or protected.near(question):
            continue
        prompt = qa_prompt(text, question, counts[kind]%4)
        refs = row['answers']['text'] if yes else MISSING
        if len(tok.encode(prompt))+64>448 or len(tok.encode(refs[0]))>32:
            continue
        dev.append(dict(kind=kind,messages=pair(prompt,refs[0]),verification=dict(kind='span',answers=refs),id=row['id']))
        passages.add(normal(text)); titles.add(normal(row['title']))
        protected.add(question); protected.add(prompt)
        counts[kind]+=1
        if counts.total()==64:
            break
    assert counts=={'answerable':32,'missing':32}
    for row in panel('dev'):
        if not any(protected.near(m['content']) for m in row['messages'] if m['role']=='user'):
            dev.append(dict(kind='instructions',messages=row['messages'],checks=row['verification']['checks'],id=row['id']))
            for m in row['messages']:
                if m['role']=='user': protected.add(m['content'])
    assert sum(r['kind']=='instructions' for r in dev)>=12
    # All source examples here were originally assigned to their training split.
    corpus = ROOT/'pretraining/experiments/solstice_broad_chat_20261111/data'
    paths = [corpus/'fresh.jsonl',corpus/'replay.jsonl']
    rows = [r for path in paths for r in lines(path)]
    rng.shuffle(rows)
    pools = {k:[] for k in ['answerable','missing','smol_constraints','verified_constraints']}
    quotas = dict(answerable=560,missing=240,smol_constraints=240,verified_constraints=240)
    seen = set()
    for r in rows:
        subset = r['subset']
        if subset not in ('squad','smol_constraints','verified_constraints') or r['split']!='train':
            continue
        v = r['verification']
        k = ('answerable' if v['answerable'] else 'missing') if subset=='squad' else subset
        if len(pools[k])==quotas[k]: continue
        msgs=r['messages']
        if len(msgs)!=2 or not answer_pass(msgs[1]['content'],v): continue
        question = r.get('question') or msgs[0]['content']
        if normal(question) in seen or protected.near(question) or protected.near(msgs[0]['content']): continue
        if subset=='squad':
            if normal(r['provenance']['article']) in titles: continue
            match=re.search(r'Passage:\s*(.*?)\s*Question:\s*(.+)$',msgs[0]['content'],re.S)
            if not match or normal(match[1]) in passages: continue
            ans=msgs[1]['content'] if k=='answerable' else rng.choice(MISSING)
            if k=='answerable' and ans.casefold() not in match[1].casefold(): continue
            msgs=pair(qa_prompt(match[1],match[2],rng.randrange(4)),ans)
        ids,_=serialize(tok,msgs)
        if len(ids)>400 or len(tok.encode(msgs[-1]['content']))>160: continue
        seen.add(normal(question))
        pools[k].append(dict(kind=k,messages=msgs,source=r['provenance'],group=r['group']))
    if {k:len(v) for k,v in pools.items()}!=quotas: raise ValueError({k:len(v) for k,v in pools.items()})
    replay={}
    original=read_json(RUN/'data.json')
    for stage in ('race','openbook'):
        usable=[]
        for row in original[stage]['train']:
            q=row['context'].rsplit('Question: ',1)[-1].removesuffix('\nAnswer:')
            if not protected.near(q): usable.append(row)
        replay[stage]=rng.sample(usable,160)
    for row in dev:
        if 'checks' in row: assert check(row['messages'][-1]['content'],row['checks'])
    frozen=dict(seed=SEED,chat=pools,dev=dev,replay=replay,source_hashes={str(p.relative_to(ROOT)):file_sha256(p) for p in paths+[val_arrow,RUN/'data.json']})
    target=BRANCH/'data.json'
    if target.exists() and read_json(target)!=frozen: raise ValueError('Frozen data changed')
    atomic_json(target,frozen)
    print('chat',quotas,'replay', {k:len(v) for k,v in replay.items()},'dev',dict(Counter(r['kind'] for r in dev)),flush=True)


if __name__=='__main__':
    make()
