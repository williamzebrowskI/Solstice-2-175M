"""One mixed SFT from the original 80B base, adding supervised ARC Easy and PIQA."""
import fcntl
import json
import random

import pyarrow.parquet as pq

import experiment_3 as previous
from context_pairs import scores
from data import ARC, HUB, PIN, ROOT, Questions, Tokenizer, atomic_json, file_sha256, normal, read_json
from free_response_data import arrow_rows
from instruction_train import run
from sft.text_eval import reference_inference
from train import PARENT_HASH, batches, encoded


OUT = ROOT / 'pretraining/runs/experiment-4'
PIQA = HUB / 'datasets--baber--piqa/snapshots/142f6d7367fd9877f0fb3b5734ea6a545f54cdd1/piqa_train.parquet'
ARC_TRAIN = ARC / 'ARC-Easy/train-00000-of-00001.parquet'
ARC_DEV = ARC / 'ARC-Easy/validation-00000-of-00001.parquet'
TRAIN_COUNTS = {'piqa': 4320, 'arc_easy': 1200}
DEV_COUNT = 384
STEPS = (630, 1100, 1425, 1660, 1900)
DATA_SEED = 4291126


def option_key(options):
    return tuple(sorted(normal(option) for option in options))


def new_examples(data):
    blocked = Questions()
    option_sets = set()
    for task, field in zip(previous.TASKS, ('question', 'question', 'goal', 'ctx')):
        for row in arrow_rows(previous.SUITE / task / 'data-00000-of-00001.arrow'):
            blocked.add(row[field])
            if task.startswith('arc'):
                option_sets.add(option_key(row['choices']['text']))
            elif task == 'piqa':
                option_sets.add(option_key([row['sol1'], row['sol2']]))
    for row in read_json(previous.SUITE / 'ifeval_inputs.json'):
        blocked.add(row['prompt'])
    chat_cases = ROOT / 'reports/benchmarks/deep44-reliable-chat-167-fp32-20261106/chat/cases.jsonl'
    for line in chat_cases.read_text().splitlines():
        for text in previous.user_turns(json.loads(line)):
            blocked.add(text)
    for group in [*data['replay'].values(), data['dev']['choices']]:
        for row in group:
            blocked.add(row['context'].rsplit('Question: ', 1)[-1].removesuffix('\nAnswer:'))
    for group in [*data['chat'].values(), data['dev']['chat'], data['dev']['format']]:
        for row in group:
            for text in previous.user_turns(row):
                blocked.add(text)

    tok = Tokenizer(PIN / 'tokenizer')
    rng = random.Random(DATA_SEED)

    def select(task, path, count):
        rows = pq.read_table(path).to_pylist()
        rng.shuffle(rows)
        result = []
        for row in rows:
            if task == 'piqa':
                stem = row['goal'].strip()
                options = [row['sol1'].strip(), row['sol2'].strip()]
                gold = int(row['label'])
            else:
                stem = row['question'].strip()
                options = [s.strip() for s in row['choices']['text']]
                gold = row['choices']['label'].index(row['answerKey'])
                if len(options) != 4:
                    continue
            key = option_key(options)
            if (not stem or any(not s for s in options) or not 0 <= gold < len(options)
                    or len(set(key)) != len(key) or key in option_sets or blocked.near(stem)):
                continue
            context = f'Question: {stem}\nAnswer:'
            if max(len(tok.encode(context + ' ' + opt)) for opt in options) > 256:
                continue
            blocked.add(stem)
            option_sets.add(key)
            result.append(dict(context=context, options=options, gold=gold))
            if len(result) == count:
                return result
        raise ValueError(f'Only {len(result)} eligible examples for {path.name}, expected {count}')

    # PIQA's public validation file is the final benchmark, so reserve our dev rows from train.
    dev = {'piqa': select('piqa', PIQA, DEV_COUNT), 'arc_easy': select('arc_easy', ARC_DEV, DEV_COUNT)}
    train = {'piqa': select('piqa', PIQA, TRAIN_COUNTS['piqa']),
             'arc_easy': select('arc_easy', ARC_TRAIN, TRAIN_COUNTS['arc_easy'])}
    return train, dev


def prepare():
    original = previous.OUT / 'data.json'
    sources = {str(p): file_sha256(p) for p in (original, PIQA, ARC_TRAIN, ARC_DEV)}
    if sources[str(original)] != read_json(previous.OUT / 'candidate/plan.json')['data_sha256']:
        raise ValueError('Experiment-3 inputs differ from its signed-off training plan')
    path = OUT / 'data.json'
    if path.exists():
        data = read_json(path)
        if data['experiment_4_inputs'] != sources or data['additional_seed'] != DATA_SEED:
            raise ValueError('Saved experiment-4 inputs differ')
        return data
    data = read_json(original)
    added, dev = new_examples(data)
    data.update(added=added, experiment_4_inputs=sources, additional_seed=DATA_SEED)
    data['dev']['added'] = dev
    settings = data['training_settings']
    settings['counts'].update(original_questions=settings['counts']['questions'],
                              questions=settings['counts']['questions'] + sum(TRAIN_COUNTS.values()),
                              added_questions=TRAIN_COUNTS, added_dev_per_task=DEV_COUNT)
    settings.update(training='Interleave the full experiment-3 schedule with 460 new 12-question updates. One adapter and one cosine schedule over 1900 updates.',
                    selection='70% experiment-3 development composite, 20% held-out PIQA raw accuracy, 10% held-out ARC Easy raw accuracy; ties by clean chat count, then earlier update.',
                    task_supervision=['arc_easy', 'piqa'])
    atomic_json(path, data)
    return data


def schedule(data, tok):
    original = previous.schedule(data, tok)
    extra = []
    for task, count in TRAIN_COUNTS.items():
        records = encoded(tok, data['added'][task])
        if len(records) != count:
            raise ValueError(f'Incomplete {task} training data')
        for indices in batches(records, 12, True):
            extra.append(('choices', [records[i] for i in indices]))
    random.Random(DATA_SEED).shuffle(extra)
    result = []
    for i, batch in enumerate(original):
        result.append(batch)
        result.extend(extra[i * len(extra) // len(original):(i + 1) * len(extra) // len(original)])
    if len(original) != 1440 or len(result) != STEPS[-1]:
        raise ValueError('Unexpected mixed curriculum length')
    return result


def evaluate(model, tok, dev, step, folder):
    original = folder / 'original_development'
    original.mkdir(exist_ok=True)
    previous.evaluate(model, tok, dev, step, original)
    name = f'dev_{step:04}.json'
    summary = read_json(original / name)['summary']
    with reference_inference(model):
        panel = scores(model, tok, dev['added'])
    summary['original_macro'] = summary['macro']
    summary['added'] = panel
    summary['macro'] = (0.70 * summary['original_macro']
                        + 0.20 * panel['piqa']['raw'] / panel['piqa']['items']
                        + 0.10 * panel['arc_easy']['raw'] / panel['arc_easy']['items'])
    atomic_json(folder / name, dict(step=step, summary=summary))
    print('Experiment-4 development', step, panel, 'selection', round(summary['macro'], 5), flush=True)


def main():
    child = OUT / 'candidate'
    child.mkdir(parents=True, exist_ok=True)
    with (OUT / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        parent = read_json(PIN / 'manifest.json')
        if (parent['phase'], parent['step'], parent['tokens']) != ('pretraining', 610352, 80000057344):
            raise ValueError('Expected the final 80B pretrained base')
        for directory, expected in previous.TEACHERS.items():
            if file_sha256(directory / 'checkpoint/model.safetensors') != expected:
                raise ValueError('Frozen teacher differs from experiment-3')
        data = prepare()
        print('Experiment-4 data ready', data['training_settings']['counts'], flush=True)
        run(OUT, PIN, parent['source_bundle'], 'experiment-4', PARENT_HASH, checkpoints=STEPS,
            batch_schedule=schedule, evaluate_dev=evaluate,
            build_choice_loss=previous.choice_loss, build_chat_loss=previous.chat_loss)
        meta = read_json(child / 'checkpoint/model.safetensors.json')
        if meta['sft_stage'] != 1 or meta['inference_export']['parent_sha256'] != PARENT_HASH:
            raise ValueError('Incorrect exported lineage')
        native = child / 'native_training_prompts.jsonl'
        with native.open('w') as stream:
            for group in [*data['replay'].values(), *data['added'].values()]:
                for row in group:
                    stream.write(json.dumps({'messages': [{'role': 'user', 'content': row['context']}]}) + '\n')
        previous.benchmark(OUT, None, previous.TASKS, ifeval_inputs=previous.STAGE_TWO / 'ifeval',
                           additional_training_prompts=(native,))
        release = ROOT / 'releases/Solstice-1/huggingface/results'
        models = {tag: previous.measured_scores(directory, release) for tag, directory in
                  [('experiment-3', previous.OUT / 'candidate'), ('experiment-4', child)]}
        atomic_json(OUT / 'comparison.json', dict(models=models, selected=read_json(child / 'selection.json'),
                    parent=parent['source_bundle'], sft_stages=1, supervised_tasks=['arc_easy', 'piqa']))


if __name__ == '__main__':
    main()
