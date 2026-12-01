#!/usr/bin/env python3
"""Recompute the public release scores from the included per-item evidence."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT/'results'/'public'


def read(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def equal(observed, recorded, metric):
    if not math.isclose(observed, recorded, abs_tol=1e-12, rel_tol=0):
        raise ValueError(f'{metric} differs from the recorded score')


def choices(expected_sha):
    folder = PUBLIC/'choices'
    report = read(folder/'results.json')
    if report['checkpoint']['files']['model.safetensors']['sha256']!=expected_sha:
        raise ValueError('Choice benchmark weight identity differs')
    if report['status']!='complete':
        raise ValueError('Incomplete choice benchmark')
    for task,spec in report['datasets'].items():
        rows = read_rows(folder/f'{task}.jsonl')
        metrics = report['results'][task]
        if len(rows)!=spec['expected_examples'] or metrics['evaluated']!=len(rows):
            raise ValueError(f'{task} count differs')
        for index,row in enumerate(rows):
            if row['index']!=index:
                raise ValueError(f'{task} row order differs')
            if (row['prediction']==row['gold'])!=row['correct'] or (row['prediction_norm']==row['gold'])!=row['correct_norm']:
                raise ValueError(f'{task} correctness flag differs')
        equal(sum(r['correct'] for r in rows)/len(rows),metrics['acc'],task+' raw accuracy')
        equal(sum(r['correct_norm'] for r in rows)/len(rows),metrics['acc_norm'],task+' normalized accuracy')
        if sum(sum(n>0 for n in r['truncated']) for r in rows)!=metrics['context_truncated_choices']:
            raise ValueError(f'{task} context truncation count differs')
        print(f'{task}: verified {len(rows):,} items')


def ifeval(expected_sha):
    folder = PUBLIC/'ifeval'
    report = read(folder/'results.json')
    if report['protocol']['model_sha256']!=expected_sha:
        raise ValueError('IFEval weight identity differs')
    if not report['complete']:
        raise ValueError('Incomplete IFEval benchmark')
    expected_keys = None
    for mode,metrics in report['metrics'].items():
        rows = read_rows(folder/f'{mode}.jsonl')
        instructions = sum(len(r['follow_instruction_list']) for r in rows)
        if len(rows)!=report['expected'] or len(rows)!=metrics['prompts'] or instructions!=metrics['instructions']:
            raise ValueError(f'IFEval {mode} evidence counts differ')
        keys = [row['key'] for row in rows]
        if len(set(keys))!=len(keys) or (expected_keys is not None and expected_keys!=keys):
            raise ValueError(f'IFEval {mode} input IDs differ')
        expected_keys = keys
        for row in rows:
            if (len(row['instruction_id_list'])!=len(row['follow_instruction_list'])
                    or row['follow_all_instructions']!=all(row['follow_instruction_list'])):
                raise ValueError(f'IFEval {mode} record differs')
        equal(sum(r['follow_all_instructions'] for r in rows)/len(rows),metrics['prompt_accuracy'],mode+' prompt accuracy')
        equal(sum(sum(r['follow_instruction_list']) for r in rows)/instructions,metrics['instruction_accuracy'],mode+' instruction accuracy')
        print(f'IFEval {mode}: verified {len(rows):,} prompts and {instructions:,} instruction decisions')


if __name__ == '__main__':
    weight = read(ROOT/'config.json')['weight_sha256']
    choices(weight)
    ifeval(weight)
