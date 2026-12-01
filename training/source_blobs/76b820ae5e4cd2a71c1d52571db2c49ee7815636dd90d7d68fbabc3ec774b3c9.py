"""Explicit, bounded continuation of a completed cooldown without resetting state."""
import copy
import math

from .common import fingerprint

KEY = 'continued_pretraining_transition'
FORMAT = 'sml-continued-pretraining-v1'
ACTION = 'explicit-continued-pretraining-transition'


def _rate(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 < value < 1


def _round_up(value, update):
    return ((value + update - 1) // update) * update


def validate_transition(recipe):
    if 'continuation_lower_lr' in recipe:
        from .continuation_lower_lr import validate as revised
        return revised(recipe)
    from .recipe import validate, tokens_per_update, learning_rate
    from .stable_schedule import training_target
    parent = copy.deepcopy(recipe)
    t = parent.pop(KEY)
    keys = {'format', 'parent_step', 'start_tokens', 'parent_contract',
            'parent_replica_hash', 'validation_fingerprint', 'requested_target_tokens',
            'end_tokens', 'requested_warmup_tokens', 'warmup_tokens', 'start_lr',
            'peak_lr', 'final_lr', 'shape', 'milestone_tokens', 'prose_exhaustion'}
    if not isinstance(t, dict) or set(t) != keys or t['format'] != FORMAT:
        raise ValueError('Invalid continued-pretraining transition')
    validate(parent)
    if t['prose_exhaustion'] != 'wiki-to-web-dclm-v1':
        raise ValueError('Unknown continuation prose exhaustion policy')
    contract = t['parent_contract']
    if (not isinstance(contract, dict) or set(contract) != {'code', 'recipe', 'data', 'tokenizer'}
            or fingerprint(parent) != contract['recipe']
            or not t['parent_replica_hash'] or not t['validation_fingerprint']):
        raise ValueError('Continuation changed unrelated settings or lost parent provenance')
    for key in ('parent_step', 'start_tokens', 'requested_target_tokens', 'end_tokens',
                'requested_warmup_tokens', 'warmup_tokens'):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError('Invalid continuation counter: ' + key)
    update = tokens_per_update(parent)
    if ('stable_cooldown_transition' not in parent
            or t['start_tokens'] != training_target(parent)
            or t['start_tokens'] != t['parent_step'] * update):
        raise ValueError('Continuation requires the completed, consistently counted cooldown')
    if (t['requested_target_tokens'] <= t['start_tokens']
            or t['end_tokens'] != t['start_tokens'] + _round_up(t['requested_target_tokens'] - t['start_tokens'], update)
            or t['warmup_tokens'] != _round_up(t['requested_warmup_tokens'], update)
            or t['start_tokens'] + t['warmup_tokens'] >= t['end_tokens']):
        raise ValueError('Invalid continuation budget or warmup')
    if (t['shape'] != 'linear-warmup-linear-decay'
            or not all(_rate(t[k]) for k in ('start_lr', 'peak_lr', 'final_lr'))
            or t['start_lr'] != learning_rate(t['start_tokens'], parent)
            or not t['final_lr'] <= t['start_lr'] < t['peak_lr']):
        raise ValueError('Invalid continuation learning rates')
    milestones = t['milestone_tokens']
    if (not isinstance(milestones, list) or not milestones
            or any(type(x) is not int or x % 1_000_000_000 or not t['start_tokens'] < x <= t['requested_target_tokens'] for x in milestones)
            or milestones != sorted(set(milestones))):
        raise ValueError('Invalid continuation checkpoint milestones')
    return parent


def continued_recipe(metadata, *, target_tokens, warmup_tokens=250_000_000,
                     peak_lr=5e-5, final_lr=1e-5, milestone_tokens=(50_000_000_000, 60_000_000_000, 70_000_000_000, 80_000_000_000)):
    from .recipe import validate, tokens_per_update, learning_rate
    previous = validate(copy.deepcopy(metadata['recipe']))
    if (KEY in previous or metadata.get('sft') or metadata.get('training_kind') == 'sft'
            or fingerprint(previous) != metadata['v2_contract']['recipe']):
        raise ValueError('Use a verified pretrained parent; resume an existing continuation unchanged')
    for value in (target_tokens, warmup_tokens):
        if type(value) is not int or value < 1:
            raise ValueError('Target and warmup must be positive integer token counts')
    update = tokens_per_update(previous)
    previous[KEY] = dict(format=FORMAT, parent_step=metadata['step'], start_tokens=metadata['tokens'],
        parent_contract=copy.deepcopy(metadata['v2_contract']), parent_replica_hash=metadata['replica_hash'],
        validation_fingerprint=metadata['validation_fingerprint'], requested_target_tokens=target_tokens,
        end_tokens=metadata['tokens'] + _round_up(target_tokens-metadata['tokens'], update),
        requested_warmup_tokens=warmup_tokens, warmup_tokens=_round_up(warmup_tokens, update),
        start_lr=learning_rate(metadata['tokens'], previous), peak_lr=peak_lr, final_lr=final_lr,
        shape='linear-warmup-linear-decay', milestone_tokens=list(milestone_tokens),
        prose_exhaustion='wiki-to-web-dclm-v1')
    return validate(previous)


def rate(tokens, recipe):
    if 'continuation_lower_lr' in recipe:
        from .continuation_lower_lr import rate as revised
        return revised(tokens, recipe)
    t = recipe[KEY]
    warm_end = t['start_tokens'] + t['warmup_tokens']
    if tokens <= t['start_tokens']:
        return t['start_lr']
    if tokens <= warm_end:
        return t['start_lr'] + (t['peak_lr']-t['start_lr']) * ((tokens-t['start_tokens']) / t['warmup_tokens'])
    if tokens >= t['end_tokens']:
        return t['final_lr']
    return t['peak_lr'] + (t['final_lr']-t['peak_lr']) * ((tokens-warm_end) / (t['end_tokens']-warm_end))


def phase(tokens, recipe):
    if 'continuation_lower_lr' in recipe:
        from .continuation_lower_lr import phase as revised
        return revised(tokens, recipe)
    t = recipe[KEY]
    if tokens < t['start_tokens'] + t['warmup_tokens']:
        return 'continuation-warmup'
    return 'continuation-complete' if tokens >= t['end_tokens'] else 'continuation-linear-decay'


def verify_transition(metadata, contract, recipe, manifest):
    from .recipe import tokens_per_update
    t = recipe[KEY]
    expected = continued_recipe(metadata, target_tokens=t['requested_target_tokens'],
        warmup_tokens=t['requested_warmup_tokens'], peak_lr=t['peak_lr'], final_lr=t['final_lr'],
        milestone_tokens=t['milestone_tokens'])
    if (recipe != expected or metadata['step'] * tokens_per_update(recipe) != metadata['tokens']
            or contract['data'] != metadata['v2_contract']['data']
            or manifest is None or fingerprint(manifest) != contract['data']):
        raise ValueError('Continuation parent, data, counters or schedule differs')
    return ACTION


def milestone_names(metadata):
    """First committed bundle at/after each milestone is kept alongside best/latest."""
    t = metadata.get('recipe', {}).get(KEY)
    if t is None:
        return []
    return [f'milestone_{n // 1_000_000_000}b' for n in t['milestone_tokens'] if metadata['tokens'] >= n]
