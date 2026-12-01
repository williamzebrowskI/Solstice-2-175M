"""One mixed SFT from the final 80B pretrained weights. Both older models are frozen teachers."""
import fcntl
import json
import random
from pathlib import Path

from data import PIN, ROOT, RUN as HISTORY, Questions, Tokenizer, atomic_json, file_sha256, normal, read_json
from free_response_data import arrow_rows
from grounded_followup import measured_scores
from instruct_2 import RUN as INSTRUCT, TASKS, development as evaluate_qa_chat
from instruction_assess import benchmark
from instruction_train import development as evaluate_chat, run
from train import PARENT_HASH, batches, encoded, token_scores
from sft.data import serialize, shifted
from sml_v1.model import TransformerConfig, TransformerLM
import mlx.core as mx
import mlx.nn as nn
import numpy as np

OUT = ROOT/'pretraining/runs/experiment-3'
STAGE_TWO = INSTRUCT/'instruction/candidate'
VERIFIED = HISTORY/'verified_transfer/candidate'
TEACHERS = {
    STAGE_TWO: '5f0bc1c4070e87c770e9c6bb5100bbe4695afd597fc1683cf1be7d6df86f1d9b',
    VERIFIED: 'd5065c5fff1692de8af714a971b89701dd62637e8dde60c6a69fc7f1c8839af9',
}
SEED = 2911263
STEPS = (480, 840, 1080, 1260, 1440)
SUITE = ROOT/'pretraining/data/benchmark_inputs_20261102'
SPOT = INSTRUCT/'stage3_evidence_transfer/chat_spotcheck_20/responses.json'


def user_turns(row):
    return [m['content'] for m in row['messages'] if m['role']=='user']


def prepare():
    qa_path = INSTRUCT/'qa/data.json'
    stage_two_path = INSTRUCT/'instruction/data.json'
    hard_path = HISTORY/'verified_transfer/data.json'
    panels_path = HISTORY/'verified_transfer/inputs.json'
    free_path = HISTORY/'free_response_branch/data.json'
    grounded_path = HISTORY/'grounded_followup/data.json'
    instruction_path = HISTORY/'instruction_branch/data.json'
    format_path = INSTRUCT/'stage3_distilled/data.json'
    inputs = (qa_path, stage_two_path, hard_path, panels_path, free_path, grounded_path, instruction_path, format_path)
    fingerprint = {str(p.relative_to(ROOT)):file_sha256(p) for p in inputs}
    path = OUT/'data.json'
    if path.exists():
        frozen = read_json(path)
        if frozen['sources']!=fingerprint or frozen['seed']!=SEED:
            raise ValueError('Saved data uses a different source or seed')
        return frozen
    rng = random.Random(SEED)
    qa, stage_two, hard, panels, free, grounded, instruction, fmt = map(read_json, inputs)
    dev = dict(choices=qa['dev']['choices'], chat=stage_two['dev']['chat'], format=fmt['dev']['format'])
    blocked = Questions()
    for task,field in zip(TASKS,('question','question','goal','ctx')):
        for row in arrow_rows(SUITE/task/'data-00000-of-00001.arrow'):
            blocked.add(row[field])
    for row in read_json(SUITE/'ifeval_inputs.json'):
        blocked.add(row['prompt'])
    def stem(row):
        return row['context'].rsplit('Question: ',1)[-1].removesuffix('\nAnswer:')
    for row in dev['choices']:
        blocked.add(stem(row))
    official_chat = ROOT/'reports/benchmarks/deep44-reliable-chat-167-fp32-20261106/chat/cases.jsonl'
    checks = [json.loads(line) for line in official_chat.read_text().splitlines()]
    checks += dev['chat']+dev['format']+panels['panels']['test']+read_json(SPOT)['cases']
    for row in checks:
        for prompt in user_turns(row):
            blocked.add(prompt)
            if prompt.endswith(' Answer briefly.'):
                blocked.add(prompt.removesuffix(' Answer briefly.'))
    all_contexts = set()
    replay = {}
    for kind,count in dict(race=3200,openbook=3600,sciq=1840).items():
        pool = qa['replay'][kind][:]
        rng.shuffle(pool)
        selected = []
        for row in pool:
            key = normal(row['context'])
            if key in all_contexts or blocked.near(stem(row)):
                continue
            selected.append(row)
            all_contexts.add(key)
            if len(selected)==count:
                break
        if len(selected)!=count:
            raise ValueError(f'Insufficient screened {kind} training examples: {len(selected)}')
        replay[kind] = selected

    # Assign overlaps to the first source so the verified hard examples retain their planned weight.
    sources = {'verified':hard['chat']['instructions'], 'free_response':sum(free['chat'].values(),[]),
               'grounded':sum(grounded['chat'].values(),[]), 'stage_two':sum(stage_two['chat'].values(),[]),
               'instruction':sum(instruction['chat'].values(),[]), 'verification_pool':panels['panels']['train']}
    tok = Tokenizer(PIN/'tokenizer')
    unique = {}
    seen = set()
    for kind,rows in sources.items():
        group = []
        for row in rows:
            turns = user_turns(row)
            key = tuple(map(normal,turns))
            if not key or key in seen or any(blocked.near(text) for text in turns):
                continue
            ids,mask = serialize(tok,row['messages'])
            if len(ids)>640 or not mask[1:].any():
                continue
            group.append(dict(messages=row['messages']))
            seen.add(key)
        rng.shuffle(group)
        unique[kind] = group
    # Up to two exposures per conversation. Transfer cases are deliberately included twice.
    chat = {k:[] for k in unique}
    priority = ('verified','stage_two','free_response','grounded','stage_two','instruction','verification_pool')
    for group in unique['verified']:
        chat['verified'].extend([group,group])
    slots = 5760-len(chat['verified'])
    for _ in range(2):
        queues = {k:v[:] for k,v in unique.items() if k!='verified'}
        for v in queues.values():
            rng.shuffle(v)
        while slots and any(queues.values()):
            for k in priority:
                if slots and queues.get(k):
                    chat[k].append(queues[k].pop())
                    slots-=1
        if not slots:
            break
    if slots:
        raise ValueError(f'Not enough distinct conversations to fill {slots} slots')
    settings = dict(batch='12 questions or 8 conversations',peak_lr=.0001,end_lr=.000016,
                    training='One attention adapter and one cosine schedule. Interleave both tasks throughout. Change ranking batches from eight to four per twelve-update block over the run.',
                    selection='Maximize 50% held-out choice score (mean raw and normalized), 40% held-out chat accuracy and 10% checked formatting accuracy. Break ties by clean responses, then earlier update.',
                    counts=dict(questions=sum(map(len,replay.values())),chat_presentations=sum(map(len,chat.values())),
                                unique_chat=len({tuple(map(normal,user_turns(r))) for v in chat.values() for r in v})),
                    teachers={str(p.relative_to(ROOT)):read_json(p/'selection.json')['model_sha256'] for p in TEACHERS},
                    choice_distillation='Gold native ranking and answer token loss, plus KL to stage two when its raw answer is correct.',
                    chat_distillation='Assistant-only cross entropy, plus KL to Verified Transfer 60 at up to 16 positions per conversation where its greedy token equals the supervised token.')
    frozen=dict(seed=SEED,chat=chat,replay=replay,dev=dev,training_settings=settings,sources=fingerprint)
    atomic_json(path,frozen)
    print('Prepared:',settings['counts'],'chat presentations by source:',{k:len(v) for k,v in chat.items()},flush=True)
    return frozen


def schedule(data,tok):
    rng=random.Random(data['seed'])
    rows = [r for group in data['replay'].values() for r in group]
    rng.shuffle(rows)
    choices = encoded(tok,rows)
    choice_batches = iter([[choices[j] for j in part] for part in batches(choices,12,True)])
    chats = []
    for group in data['chat'].values():
        for row in group:
            seq = shifted(*serialize(tok,row['messages']))
            chats.append((row.get('matched_bucket_length',len(seq[0])),seq))
    rng.shuffle(chats)
    # Bucket small random windows to reduce padding without sorting the curriculum by length.
    chat_batches = []
    for start in range(0,len(chats),128):
        window = [seq for _,seq in sorted(chats[start:start+128],key=lambda entry:entry[0])]
        chat_batches.extend([window[i:i+8] for i in range(0,len(window),8)])
    rng.shuffle(chat_batches)
    chat_batches = iter(chat_batches)
    steps = []
    for block in range(120):
        n = round(8-4*block/119)
        kinds = ['choices']*n + ['chat']*(12-n)
        rng.shuffle(kinds)
        steps.extend((k,next(choice_batches if k=='choices' else chat_batches)) for k in kinds)
    assert next(choice_batches,None) is None and next(chat_batches,None) is None
    return steps


def teacher(folder,cfg):
    p = folder/'checkpoint'
    model = TransformerLM(TransformerConfig(**cfg))
    model.load_weights([(k,v.astype(mx.bfloat16)) for k,v in mx.load(str(p/'model.safetensors')).items()],strict=True)
    model.freeze()
    model.eval()
    mx.eval(model.parameters())
    return model


def choice_loss(base,cfg):
    guide=teacher(STAGE_TWO,cfg)
    def loss(model,prefix,seq,pos,targets,gold):
        args=(prefix,seq,pos,targets)
        values,lengths=token_scores(model,*args)
        reference=mx.stop_gradient(token_scores(guide,*args)[0])
        scale=mx.sqrt(lengths.mean(axis=1,keepdims=True))
        logits=values/scale
        native=.8*nn.losses.cross_entropy(logits,gold)-.2*(values/lengths)[mx.arange(len(gold)),gold]
        ref_log=nn.log_softmax(reference/(1.5*scale),axis=-1)
        kl=(mx.exp(ref_log)*(ref_log-nn.log_softmax(logits/1.5,axis=-1))).sum(axis=-1)
        return (native+.35*2.25*(reference.argmax(axis=-1)==gold)*kl).mean()
    return loss


def chat_loss(base,cfg):
    guide=teacher(VERIFIED,cfg)
    def loss(model,x,y):
        out=model(x,targets=y)
        mask=y!=-100
        supervised=((out['token_loss']*mask).sum(axis=1)/mask.sum(axis=1)).mean()
        rows,cols=[],[]
        for i,m in enumerate(np.asarray(mask)):
            positions=np.flatnonzero(m)
            chosen=positions[np.linspace(0,len(positions)-1,min(16,len(positions)),dtype=int)]
            rows.extend([i]*len(chosen))
            cols.extend(chosen.tolist())
        idx=mx.array(rows),mx.array(cols)
        # Compute teacher vocabulary scores only at the selected answer positions.
        hidden=guide.embed(x)
        for block in guide.blocks:
            hidden,_=block(hidden)
        ref=mx.stop_gradient(guide.embed.as_linear(guide.norm(hidden[idx])).astype(mx.float32))
        ref_log=nn.log_softmax(ref/1.5,axis=-1)
        logits=out['logits'][idx].astype(mx.float32)
        kl=(mx.exp(ref_log)*(ref_log-nn.log_softmax(logits/1.5,axis=-1))).sum(axis=-1)
        agree=ref.argmax(axis=-1)==y[idx]
        return supervised+.3*2.25*(kl*agree).sum()/mx.maximum(agree.sum(),1)
    return loss


def evaluate(model,tok,dev,n,folder):
    general_dir,format_dir=folder/'general_dev',folder/'format_dev'
    general_dir.mkdir(exist_ok=True)
    format_dir.mkdir(exist_ok=True)
    evaluate_qa_chat(model,tok,dev,n,general_dir)
    evaluate_chat(model,tok,dev['format'],n,format_dir)
    name=f'dev_{n:04}.json'
    summary=read_json(general_dir/name)['summary']
    fmt=read_json(format_dir/name)['summary']
    summary.update(format=fmt,macro=.5*summary['choice_accuracy']+.4*summary['chat']['macro']+.1*fmt['macro'])
    atomic_json(folder/name,dict(step=n,summary=summary))
    print('experiment-3 selection score at update',n,round(summary['macro'],4),flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    child=OUT/'candidate'
    child.mkdir(exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        parent=read_json(PIN/'manifest.json')
        assert (parent['phase'],parent['step'],parent['tokens'])==('pretraining',610352,80000057344)
        for directory,expected in TEACHERS.items():
            actual=file_sha256(directory/'checkpoint/model.safetensors')
            assert actual==read_json(directory/'selection.json')['model_sha256'] and actual==expected
        data=prepare()
        run(OUT,PIN,parent['source_bundle'],'experiment-3',PARENT_HASH,
            checkpoints=STEPS,batch_schedule=schedule,evaluate_dev=evaluate,
            build_choice_loss=choice_loss,build_chat_loss=chat_loss)
        metadata=read_json(child/'checkpoint/model.safetensors.json')
        assert metadata['sft_stage']==1 and metadata['pretraining_tokens']==80000057344
        assert metadata['inference_export']['parent_sha256']==PARENT_HASH
        native=child/'native_training_prompts.jsonl'
        with native.open('w') as stream:
            for group in data['replay'].values():
                for row in group:
                    stream.write(json.dumps(dict(messages=[dict(role='user',content=row['context'])]))+'\n')
        benchmark(OUT,None,TASKS,ifeval_inputs=STAGE_TWO/'ifeval',additional_training_prompts=(native,))
        release=ROOT/'releases/Solstice-1/huggingface/results'
        result={k:measured_scores(p,release) for k,p in [('experiment-3',child),('stage_two',STAGE_TWO),('verified_transfer_60',VERIFIED)]}
        atomic_json(OUT/'comparison.json',dict(parent=parent['source_bundle'],sft_stages=metadata['sft_stage'],
                    selected=read_json(child/'selection.json'),models=result))
        print('Full comparison is ready.',flush=True)


if __name__=='__main__':
    main()
