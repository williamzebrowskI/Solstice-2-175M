#!/usr/bin/env python3
"""Reproduce the release's public evaluation from the native package."""
import argparse
import dataclasses
import hashlib
import json
import os
import random
import sys
from pathlib import Path

from choices import example, predictions, score_choices

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VENDOR = HERE / 'vendor' / 'ifeval'
MANIFEST = HERE / 'input_manifest.json'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def write_rows(path, rows):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f'{path.name} differs from the recorded SHA-256')
    return path


def native_model(weights):
    sys.path.insert(0, str(ROOT))
    from inference import ChatModel
    return ChatModel(weights=weights)


def select_count(total, limit):
    return min(total, limit) if limit else total


def choices(args, manifest):
    settings = read(ROOT/'config.json')
    identity = dict(model_sha256=settings['weight_sha256'], num_fewshot=0, chat_template=False,
                    precision='float32', choice_batch_size=4, chunk_tokens=128, datasets=manifest['tasks'])
    write_identity(args.output, identity)
    from datasets import load_dataset, load_from_disk

    runner = native_model(args.weights)
    results = {}
    for task, spec in manifest['tasks'].items():
        if args.frozen_data:
            for filename, expected in manifest['files'].items():
                if filename.startswith(task+'/'):
                    verify(args.frozen_data/filename, expected)
            dataset = load_from_disk(str(args.frozen_data/task))
        else:
            dataset = load_dataset(spec['path'], spec['name'], split=spec['split'], revision=spec['revision'])
        if len(dataset) != spec['expected_examples']:
            raise ValueError(f'{task} row count differs from the recorded dataset')
        count = select_count(len(dataset), args.limit)
        path = args.output/f'{task}.jsonl'
        rows = load_rows(path)
        if any(row['index'] != i for i,row in enumerate(rows)) or len(rows) > len(dataset):
            raise ValueError(f'{task} saved results are out of order or have an invalid row count')
        with path.open('a') as stream:
            for index in range(len(rows), count):
                context, options, gold = example(task, dataset[index])
                scored = []
                for start in range(0, len(options), 4):
                    scored.extend(score_choices(runner, context, options[start:start+4]))
                values, truncated = map(list, zip(*scored, strict=True))
                raw, normalized = predictions(values, options)
                record = dict(index=index, scores=values, gold=gold, prediction=raw,
                              prediction_norm=normalized, correct=raw==gold,
                              correct_norm=normalized==gold, truncated=truncated)
                stream.write(json.dumps(record, allow_nan=False)+'\n')
                stream.flush()
                rows.append(record)
                if (index+1)%100==0 or index+1==count:
                    print(f'{task} {index+1}/{count}', flush=True)
        scored = rows[:count]
        results[task] = dict(
            evaluated=count, expected=len(dataset), complete=count==len(dataset),
            acc=sum(row['correct'] for row in scored)/count,
            acc_norm=sum(row['correct_norm'] for row in scored)/count,
            context_truncated_choices=sum(sum(n>0 for n in row['truncated']) for row in scored),
        )
    write(args.output/'results.json', dict(protocol=identity, results=results))
    print(json.dumps(results, indent=2))


def write_identity(output, protocol):
    path = output/'protocol.json'
    if path.is_file() and read(path) != protocol:
        raise ValueError('The output directory contains results from a different benchmark protocol')
    write(path, protocol)


def ifeval_inputs(args, source, manifest):
    fixture = 'ifeval_inputs.json'
    checksum = manifest['files'][fixture]
    if args.frozen_data:
        return read(verify(args.frozen_data/fixture, checksum))
    path = args.output/'inputs.json'
    if not path.is_file():
        from datasets import load_dataset
        dataset = load_dataset(source['dataset'], 'default', split='train', revision=source['dataset_revision'])
        inputs = [
            dict(key=int(row['key']), prompt=row['prompt'], instruction_id_list=list(row['instruction_id_list']),
                 kwargs=[{k:v for k,v in item.items() if v is not None} for item in row['kwargs']])
            for row in dataset
        ]
        write(path, inputs)
    return read(verify(path, checksum))


def ifeval_score(inputs, records):
    from instruction_following_eval import evaluation_lib
    metrics, evidence = {}, {}
    for mode in ('strict', 'loose'):
        evaluate = getattr(evaluation_lib, 'test_instruction_following_'+mode)
        rows = []
        for index, (item, record) in enumerate(zip(inputs, records, strict=True)):
            random.seed(2026)
            scored = evaluate(evaluation_lib.InputExample(**item), {item['prompt']: record['response']})
            row = dataclasses.asdict(scored)
            row.pop('prompt')
            rows.append(dict(dataset_row_index=index, **row))
        instructions = sum(len(row['follow_instruction_list']) for row in rows)
        metrics[mode] = dict(
            prompt_accuracy=sum(row['follow_all_instructions'] for row in rows)/len(rows),
            instruction_accuracy=sum(sum(row['follow_instruction_list']) for row in rows)/instructions,
            prompts=len(rows), instructions=instructions,
        )
        evidence[mode] = rows
    return metrics, evidence


def prepare_ifeval_runtime(path):
    import nltk
    from langdetect import DetectorFactory
    DetectorFactory.seed = 2026
    nltk.data.path.insert(0, str(path))
    try:
        english = nltk.data.find('tokenizers/punkt_tab/english/')
    except LookupError:
        nltk.download('punkt_tab', download_dir=str(path), quiet=True)
        english = nltk.data.find('tokenizers/punkt_tab/english/')
    for name, expected in read(VENDOR/'punkt_english_sha256.json').items():
        with english.join(name).open() as f:
            actual = hashlib.sha256(f.read()).hexdigest()
        if actual != expected:
            raise ValueError(f'English Punkt resource differs from recorded bytes: {name}')


def ifeval(args, manifest):
    sys.path.insert(0, str(VENDOR))
    source = read(VENDOR/'source.json')
    settings = read(ROOT/'config.json')
    inputs = ifeval_inputs(args, source, manifest)
    expected = source['expected_prompts']
    if len(inputs) != expected or len({item['key'] for item in inputs}) != expected:
        raise ValueError('IFEval inputs are incomplete or contain duplicate keys')
    evaluator = VENDOR/'instruction_following_eval'
    for name, sha1 in source['evaluator_blob_sha1'].items():
        body = (evaluator/name).read_bytes()
        if hashlib.sha1(f'blob {len(body)}\0'.encode()+body).hexdigest() != sha1:
            raise ValueError(f'Pinned Google evaluator changed: {name}')
    identity = dict(
        model_sha256=settings['weight_sha256'], dataset=source['dataset'], dataset_revision=source['dataset_revision'],
        google_research_commit=source['google_research_commit'], max_tokens=1024, temperature=0,
        repetition_penalty=1, prompt_truncation=False, compute_precision='float32',
        system_prompt=None, serialization=settings['serialization'], dataset_sha256=manifest['files']['ifeval_inputs.json'],
    )
    write_identity(args.output, identity)
    prepare_ifeval_runtime(args.output/'nltk_data')
    selected = inputs[:select_count(expected, args.limit)]
    response_path = args.output/'responses.jsonl'
    records = load_rows(response_path)
    if len(records) > len(inputs) or any(record['key'] != inputs[i]['key'] for i,record in enumerate(records)):
        raise ValueError('Saved IFEval rows are out of order or have an invalid row count')
    if len(records) < len(selected):
        runner = native_model(args.weights)
        from greedy import generate
        first = min(3, len(selected))
        exact = []
        for item in selected[:first]:
            messages = [dict(role='user', content=item['prompt'])]
            prompt_tokens = len(runner.prepare(messages, 1))
            limit = min(1024, runner.config['context_limit']-prompt_tokens)
            original = runner.generate(messages, max_new_tokens=limit, temperature=0)
            fast = generate(runner.model, runner.tokenizer, messages, limit=limit)
            exact.append(fast == dict(text=original['text'], tokens=original['output_tokens'],
                                     stop_reason=original['stop_reason']))
        if not all(exact):
            raise ValueError('Greedy decoder parity failed; use the recorded package runtime')
        write(args.output/'generation_receipt.json', dict(reference_examples=first, identical=exact))
        with response_path.open('a') as stream:
            for index, item in enumerate(selected[len(records):], start=len(records)):
                messages = [dict(role='user',content=item['prompt'])]
                prompt_tokens = len(runner.prepare(messages, 1))
                limit = min(1024, runner.config['context_limit']-prompt_tokens)
                response = generate(runner.model, runner.tokenizer, messages, limit=limit)
                row = dict(dataset_row_index=index, key=item['key'], response=response['text'],
                           tokens=response['tokens'], stop_reason=response['stop_reason'],
                           prompt_tokens=prompt_tokens, effective_max_tokens=limit)
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                stream.flush()
                records.append(row)
                if (index+1)%10==0 or index+1==len(selected):
                    print(f'IFEval {index+1}/{len(selected)}',flush=True)
    records = records[:len(selected)]
    metrics, evidence = ifeval_score(selected, records)
    for mode, rows in evidence.items():
        write_rows(args.output/f'{mode}.jsonl', rows)
    result = dict(
        protocol=identity, evaluated=len(records), expected=expected, complete=len(records)==expected,
        token_limited=sum(row['stop_reason']=='token_limit' for row in records),
        context_limited=sum(row['effective_max_tokens']<1024 for row in records), metrics=metrics,
    )
    write(args.output/'results.json', result)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('choices', 'ifeval'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path, help='Matching weights if stored outside the release directory')
    parser.add_argument('--frozen-data', type=Path, help='Use the exact saved benchmark fixtures if you already have them')
    parser.add_argument('--limit', type=int, default=0, help='Maximum questions per task for smoke tests. Zero runs the full splits.')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    args.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (args.output/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (choices if args.task == 'choices' else ifeval)(args, read(MANIFEST))


if __name__ == '__main__':
    main()
