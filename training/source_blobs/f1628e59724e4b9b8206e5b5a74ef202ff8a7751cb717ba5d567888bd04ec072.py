"""One 80B-base SFT combining the complete retained curriculum with paired complete-message revisions."""
import fcntl
import json
import random
import secrets
from pathlib import Path

import experiment_6 as six
from experiment_7_data import demonstrations
from data import Questions, Tokenizer, atomic_json, file_sha256, normal, read_json
from sft.data import serialize, shifted
from sml_v1.model import TransformerConfig, TransformerLM

OUT = six.OUT.parent/'experiment-7'
BASE_STEP = 2172
STEP = 2332
PANEL_HASH = 'c00cf13aff4e145c5b190809aaabce65169cd0b7b2d268cbe9ef35fe97d94e8f'
SIX_HASH = 'b0ab2803a29bb23281071ff542370f0c72076b0c02b20d1826d7721c20dab6ec'


def freeze_panel():
    source = Path(__file__).with_name('experiment_7_cases.json')
    target = OUT/'panel.json'
    if file_sha256(source) != PANEL_HASH:
        raise ValueError('Changed blind panel')
    if not target.exists():
        target.write_bytes(source.read_bytes())
    if file_sha256(target) != PANEL_HASH:
        raise ValueError('Saved panel differs')
    return read_json(target)


def prepare(panel, *, output_dir=OUT, overrides=None, additional_examples=None):
    previous = six.OUT/'data.json'
    previous_plan = read_json(six.OUT/'candidate/plan.json')
    if file_sha256(previous) != previous_plan['data_sha256']:
        raise ValueError('Experiment 6 source data changed')
    data = read_json(previous)
    panel_turns = [t for cases in panel.values() for case in cases for t in case]
    blocked = Questions()
    for t in panel_turns:
        blocked.add(t)
    with (six.OUT/'candidate/training_prompts.jsonl').open() as stream:
        for line in stream:
            for prompt in six.four.previous.user_turns(json.loads(line)):
                if blocked.near(prompt):
                    raise ValueError(f'Panel overlap with baseline: {prompt}')
    for task,field in zip(six.four.previous.TASKS,('question','question','goal','ctx')):
        for row in six.four.arrow_rows(six.four.previous.SUITE/task/'data-00000-of-00001.arrow'):
            blocked.add(row[field])
    for row in read_json(six.four.previous.SUITE/'ifeval_inputs.json'):
        blocked.add(row['prompt'])
    chat_cases = six.ROOT/'reports/benchmarks/deep44-reliable-chat-167-fp32-20261106/chat/cases.jsonl'
    for line in chat_cases.read_text().splitlines():
        for text in six.four.previous.user_turns(json.loads(line)):
            blocked.add(text)
    for row in data['dev']['chat']+data['dev']['format']:
        for text in six.four.previous.user_turns(row):
            blocked.add(text)
    for turns in [*six.REVIEW,*(c[1] for c in six.conversation_checks()),*(c[1] for c in six.development_dialogues())]:
        for t in turns:
            blocked.add(t)
    seen = {tuple(map(normal,six.four.previous.user_turns(row))) for source in ['chat','conversations','format_replay'] for rows in data[source].values() for row in rows}
    pools = demonstrations(blocked,seen)
    if additional_examples is not None:
        pools.update(additional_examples(blocked,seen))
    data['revision_dialogue'] = pools
    settings = data['training_settings']
    settings.update(lr_horizon_updates=previous_plan['updates'], selection='Fixed update 2332.',
                    training='All 2172 baseline batches plus 160 interleaved batches of paired revisions. Both complete assistant turns are supervised.')
    settings['counts'].update(format_batches=128,native_replay_batches=0,extra_dialogue_presentations=8*six.EARLY_DIALOGUE_BATCHES,
                              new_authored_examples={key:len(rows) for key,rows in pools.items()})
    settings.update(overrides or {})
    with (output_dir/'extra_revision_prompts.jsonl').open('w') as stream:
        for rows in pools.values():
            for row in rows:
                stream.write(json.dumps(row)+'\n')
    data['matched_source_sha256']=previous_plan['data_sha256']
    dest=output_dir/'data.json'
    if dest.exists() and read_json(dest)!=data:
        raise ValueError('Changed training data')
    atomic_json(dest,data)
    return data


def schedule(data,tok,contrast=None):
    baseline=six.schedule(data,tok)[:BASE_STEP]
    rng=random.Random(73722)
    encoded=[]
    for rows in data['revision_dialogue'].values():
        for row in rows:
            messages=row['messages']
            ids,mask=serialize(tok,messages)
            chat=shifted(ids,mask)
            encoded.append((chat,contrast(tok,messages)) if contrast else chat)
    rng.shuffle(encoded)
    if contrast:
        encoded.sort(key=lambda row:len(row[0][0])//48)
        additions=[('joint',tuple(zip(*encoded[i:i+8]))) for i in range(0,len(encoded),8)]
    else:
        encoded.sort(key=lambda pair:len(pair[0])//48)
        additions=[('chat',encoded[i:i+8]) for i in range(0,len(encoded),8)]
    rng.shuffle(additions)
    result=[]
    for i,batch in enumerate(baseline):
        result.append(batch)
        result.extend(additions[i*len(additions)//BASE_STEP:(i+1)*len(additions)//BASE_STEP])
    if len(result)!=STEP:
        raise ValueError('Incomplete revision curriculum')
    return result


def paired_outputs(panel, *, output_dir=OUT, baseline=six.OUT, baseline_step=BASE_STEP,candidate_step=STEP):
    output=output_dir/'blind_pairs.json'
    keyfile=output_dir/'blind_key.json'
    if output.exists():
        if not keyfile.is_file():
            raise ValueError('Missing blind key')
        return
    replies=[]
    ids=[]
    for folder in (baseline/'candidate', output_dir/'candidate'):
        pin=folder/'checkpoint'
        selected=read_json(folder/'selection.json')
        digest=file_sha256(pin/'model.safetensors')
        if digest!=selected['model_sha256'] or selected['step']!=(baseline_step if folder.parent==baseline else candidate_step):
            raise ValueError('Checkpoint identity mismatch')
        ids.append(digest)
        model=TransformerLM(TransformerConfig(**read_json(pin/'model.safetensors.json')['recipe']['model']))
        model.load_weights(str(pin/'model.safetensors'),strict=True)
        model.eval()
        tok=Tokenizer(pin/'tokenizer')
        replies.append([six.rollout(model,tok,turns) for cases in panel.values() for turns in cases])
        del model
    rows=[]
    keys=[]
    for idx,(group,turns) in enumerate((k,t) for k,cases in panel.items() for t in cases):
        a=secrets.randbelow(2)
        rows.append(dict(id=idx+1,group=group,turns=turns,A=replies[a][idx],B=replies[1-a][idx]))
        keys.append(dict(id=idx+1,A=ids[a],B=ids[1-a]))
    atomic_json(keyfile,keys)
    atomic_json(output,rows)


def main():
    child=OUT/'candidate'
    child.mkdir(parents=True,exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        panel=freeze_panel()
        atomic_json(OUT/'rubric.json',read_json(Path(__file__).with_name('experiment_7_rubric.json')))
        if file_sha256(six.OUT/'candidate/checkpoint/model.safetensors')!=SIX_HASH:
            raise ValueError('Unexpected Experiment 6 checkpoint')
        for folder,digest in six.four.previous.TEACHERS.items():
            if file_sha256(folder/'checkpoint/model.safetensors') != digest:
                raise ValueError('Teacher changed')
        data=prepare(panel)
        parent=read_json(six.PIN/'manifest.json')
        if parent['step']!=610352 or parent['tokens']!=80000057344:
            raise ValueError('Wrong pretrained base')
        print('Experiment 7 paired full-message revisions',data['training_settings']['counts'],flush=True)
        six.run(OUT,six.PIN,parent['source_bundle'],'experiment-7',six.PARENT_HASH,checkpoints=(STEP,),
                batch_schedule=schedule,evaluate_dev=six.evaluate,
                build_choice_loss=six.four.previous.choice_loss,build_chat_loss=six.four.previous.chat_loss)
        paired_outputs(panel)
        print('30 blinded conversation pairs ready',flush=True)
        # Additional non-base training pools match Experiment 6; the evaluator reads this run's own base chat rows.
        six.four.previous.benchmark(OUT,None,six.four.previous.TASKS,ifeval_inputs=six.four.previous.STAGE_TWO/'ifeval',
                                    additional_training_prompts=(six.OUT/'candidate/extra_prompts.jsonl',OUT/'extra_revision_prompts.jsonl'))
        release=six.ROOT/'releases/Solstice-1/huggingface/results'
        models={name:six.four.previous.measured_scores(folder,release) for name,folder in
                [('experiment_7',child),('experiment_6',six.OUT/'candidate'),('experiment_4_168',six.four.OUT/'chat-boundaries/candidate')]}
        atomic_json(OUT/'comparison.json',dict(models=models,step=STEP,parent_sha256=six.PARENT_HASH))
        print('Full benchmarks complete',flush=True)


if __name__=='__main__':
    main()
