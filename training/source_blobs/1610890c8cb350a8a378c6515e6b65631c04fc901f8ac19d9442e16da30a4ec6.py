"""Tune only the two existing chat delimiter embeddings of experiment-4."""
import fcntl
import hashlib
import json
import random

from data import ROOT, Questions, Tokenizer, atomic_json, file_sha256, normal, read_json
from experiment_3 import SUITE, TASKS, user_turns
from free_response_data import CACHE, arrow_rows
from grounded_followup import measured_scores
from instruction_assess import benchmark
from instruction_data import pair
from instruction_train import development, run
from sft.data import serialize, shifted
from sft.lora_adapter import TrainableChatEmbedding
from sft.verified_rules import check_rules, public_rules
from verified_transfer import SCIQ
import mlx.core as mx
from mlx.utils import tree_flatten


PARENT = ROOT / 'pretraining/runs/experiment-4/candidate'
PARENT_SHA = 'c1512a907c1c1fd01baf9b379cd0fbf0d63964c151ecc18788554b2bd4d658e9'
OUT = PARENT.parent / 'chat-boundaries'
SMOL = CACHE / 'HuggingFaceTB___smoltalk/smol-constraints/0.0.0/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa'
SEED = 4291130
STEPS = (40, 96, 168, 256)


def attach(model, config):
    model.freeze()
    model.embed = TrainableChatEmbedding(model.embed, config['trainable_token_ids'])
    trainable = dict(tree_flatten(model.trainable_parameters()))
    if set(trainable) != {'embed.token_delta'} or trainable['embed.token_delta'].size != 1152:
        raise ValueError('Expected only the two chat token rows')


def merge(model, optimizer, base):
    delta = dict(tree_flatten(optimizer.state))['embed.token_delta.master']
    weights = dict(base)
    weights['embed.weight'] = base['embed.weight'].at[mx.array([2, 3])].add(delta)
    return weights


def prepare():
    path = OUT / 'data.json'
    source_paths = [PARENT.parent/'data.json', SMOL/'smoltalk-train.arrow', SMOL/'smoltalk-test.arrow',
                    SCIQ/'sciq-train.arrow', SCIQ/'sciq-validation.arrow']
    hashes = {str(p.relative_to(ROOT)): file_sha256(p) for p in source_paths}
    if path.exists():
        saved = read_json(path)
        if saved['sources'] != hashes or saved['seed'] != SEED:
            raise ValueError('Saved data does not match the trial inputs')
        return
    tok = Tokenizer(PARENT/'checkpoint/tokenizer')
    original = read_json(source_paths[0])
    rng = random.Random(SEED)
    blocked = Questions()
    for task, field in zip(TASKS, ('question','question','goal','ctx')):
        for row in arrow_rows(SUITE/task/'data-00000-of-00001.arrow'):
            blocked.add(row[field])
    for row in read_json(SUITE/'ifeval_inputs.json'):
        blocked.add(row['prompt'])
    for r in original['dev']['choices'] + sum(original['dev']['added'].values(), []):
        blocked.add(r['context'].rsplit('Question: ',1)[-1].removesuffix('\nAnswer:'))
    chat_cases = ROOT/'reports/benchmarks/deep44-reliable-chat-167-fp32-20261106/chat/cases.jsonl'
    for p in [PARENT/'training_prompts.jsonl', chat_cases]:
        for line in p.read_text().splitlines():
            for text in user_turns(json.loads(line)):
                blocked.add(text.rsplit('Question: ',1)[-1].removesuffix('\nAnswer:'))
    for row in original['dev']['chat'] + original['dev']['format']:
        for text in user_turns(row):
            blocked.add(text)

    def natural(split, count, limit):
        rows = arrow_rows(SMOL/f'smoltalk-{split}.arrow')
        rng.shuffle(rows)
        kept = []
        for row in rows:
            messages = row['messages']
            if [m['role'] for m in messages] != ['user','assistant']:
                continue
            prompt, answer = [m['content'] for m in messages]
            if not (6 <= len(tok.encode(answer)) <= limit) or len(tok.encode(prompt)) > 256:
                continue
            try:
                rules = public_rules(prompt)
            except ValueError:
                continue
            if not check_rules(answer,rules) or blocked.near(prompt):
                continue
            blocked.add(prompt)
            kept.append(dict(id=hashlib.sha256(prompt.encode()).hexdigest()[:20],kind='natural',
                             messages=messages,verification=dict(kind='rules',rules=rules)))
            if len(kept) == count:
                return kept
        raise ValueError(f'Only {len(kept)} eligible natural examples in {split}')

    def grounded(split, count):
        rows = arrow_rows(SCIQ/f'sciq-{split}.arrow')
        rng.shuffle(rows)
        pool = []
        train = split == 'train'
        for row in rows:
            q,a = row['question'].strip(),row['correct_answer'].strip()
            if not (a.isascii() and a.islower() and 1 <= len(a.split()) <= 6 and len(q) < 220):
                continue
            if blocked.near(q):
                continue
            blocked.add(q)
            pool.append((q,a))
        out = []
        for i in range(count):
            q,a = pool.pop()
            k = i%8
            if k == 0:
                instruction = 'Write the answer entirely in capital letters.' if train else 'Give only the answer, using uppercase throughout.'
                answer = a.upper()
            elif k == 1:
                instruction = 'Enclose the answer in straight double quotes.' if train else 'Return the answer inside a pair of double quotation marks.'
                answer = json.dumps(a)
            elif k == 2:
                instruction = 'Use lowercase and emphasize the whole answer with a single asterisk on each side.' if train else 'Give the answer in italics using * on either side. Use lower case.'
                answer = '*'+a+'*'
            elif k == 3:
                instruction = 'Give only a JSON object with the key "answer" and the answer as a string.' if train else 'Put your answer in the string field "answer" of a JSON object.'
                answer = json.dumps({'answer':a})
            elif k == 4:
                instruction = 'First copy the question verbatim. Put the answer on the next line.' if train else 'Echo the exact question on line one, then answer it on line two.'
                answer = q+'\n'+a
            elif k == 5:
                instruction = 'Wrap your answer in double angle brackets as a title.' if train else 'Make the answer a title using << and >>.'
                answer = '<<'+a+'>>'
            else:
                second,b = pool.pop()
                q = q+'\n'+second
                if k == 6:
                    instruction = 'Return the two answers in order as two bullet points, starting each line with "* ".' if train else 'List the answers in question order. Give each its own line beginning with an asterisk and a space.'
                    answer = '* '+a+'\n* '+b
                else:
                    instruction = 'Use two lowercase paragraphs, one answer per paragraph, separated by a blank line.' if train else 'In lower case, give each answer its own paragraph with an empty line between them.'
                    answer = a+'\n\n'+b
            prompt = q+'\n'+instruction
            out.append(dict(id=f'science-{split}-{i}',kind='grounded',messages=pair(prompt,answer),
                            verification=dict(kind='verbatim_format',answers=[answer])))
        return out

    dev = natural('test',64,72) + grounded('validation',48)
    for kind in sorted({r['kind'] for r in original['dev']['chat']}):
        dev.extend(rng.sample([r for r in original['dev']['chat'] if r['kind']==kind],8))
    replay = {}
    for group in original['chat'].values():
        for row in group:
            replay[tuple(normal(s) for s in user_turns(row))] = row
    chat = dict(natural=natural('train',768,176), grounded=grounded('train',768),
                replay=rng.sample(list(replay.values()),512))
    settings = dict(adapter=dict(method='chat-boundary-embeddings',trainable_token_ids=[2,3]),
                    batch=8,peak_lr=.0015,end_lr=.00015,counts={k:len(v) for k,v in chat.items()},
                    training='Supervise only assistant turns, mixing 3 natural, 3 grounded formatting and 2 general chat examples per update.',
                    selection='70% natural format pass rate, 15% exact content and format, 15% general chat success. Break ties by clean responses then earlier step.')
    atomic_json(path,dict(seed=SEED,sources=hashes,chat=chat,dev=dev,training_settings=settings))


def schedule(data,tok):
    rng = random.Random(data['seed'])
    groups = {}
    for name,rows in data['chat'].items():
        seq = [shifted(*serialize(tok,r['messages'])) for r in rows]
        rng.shuffle(seq)
        groups[name] = iter(seq)
    steps = []
    for _ in range(STEPS[-1]):
        rows = [next(groups[k]) for k in ('natural',)*3+('grounded',)*3+('replay',)*2]
        steps.append(('chat',rows))
    return steps


def evaluate(model,tok,dev,step,folder):
    responses = folder/'development'
    responses.mkdir(exist_ok=True)
    development(model,tok,dev,step,responses)
    name = f'dev_{step:04}.json'
    s = read_json(responses/name)['summary']
    rate = {k:s['correct'][k]/n for k,n in s['counts'].items()}
    general = [v for k,v in rate.items() if k not in ('natural','grounded')]
    s['macro'] = .70*rate['natural'] + .15*rate['grounded'] + .15*sum(general)/len(general)
    atomic_json(folder/name,dict(step=step,summary=s))


def main():
    child = OUT/'candidate'
    child.mkdir(parents=True,exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pin = PARENT/'checkpoint'
        if read_json(PARENT/'selection.json')['model_sha256'] != PARENT_SHA:
            raise ValueError('Expected experiment-4 update 1900')
        prepare()
        run(OUT,pin,'experiment-4-step-1900','experiment-4-chat-boundaries',PARENT_SHA,
            checkpoints=STEPS,batch_schedule=schedule,evaluate_dev=evaluate,attach_adapter=attach,merge_adapter=merge)
        benchmark(OUT,PARENT,TASKS)
        release = ROOT/'releases/Solstice-1/huggingface/results'
        metrics = {label:measured_scores(folder,release) for label,folder in [('experiment-4',PARENT),('chat-boundaries',child)]}
        atomic_json(OUT/'comparison.json',dict(models=metrics,selection=read_json(child/'selection.json'),parent=PARENT_SHA))


if __name__ == '__main__':
    main()
