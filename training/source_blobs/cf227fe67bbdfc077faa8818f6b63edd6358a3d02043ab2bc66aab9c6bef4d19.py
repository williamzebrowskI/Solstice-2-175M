"""One checkpoint-anchored reduction within the existing 80B continuation."""
import copy

from .common import fingerprint
from .continued_schedule import KEY as CONTINUATION, rate as original_rate
from .recipe import tokens_per_update

KEY = 'continuation_lower_lr'
TARGET_LR = 2e-5
TRANSITION_TOKENS = 100_000_000


def settings(parent, step, replica):
    update = tokens_per_update(parent)
    original = parent[CONTINUATION]
    if type(step) is not int or not isinstance(replica, str) or len(replica) != 64:
        raise ValueError('Lower LR requires an identified parent checkpoint')
    start = step * update
    end = start + ((TRANSITION_TOKENS + update - 1) // update) * update
    start_lr = original_rate(start, parent)
    if (original['requested_target_tokens'] != 80_000_000_000
            or start < original['start_tokens'] + original['warmup_tokens']
            or end >= original['end_tokens']
            or not original['final_lr'] < TARGET_LR < original_rate(end, parent)):
        raise ValueError('Lower LR requires a continuation checkpoint above the new rate')
    return dict(parent_step=step, parent_replica_hash=replica, parent_recipe=fingerprint(parent),
                start_tokens=start, start_lr=start_lr, transition_end_tokens=end,
                target_lr=TARGET_LR, end_tokens=original['end_tokens'], final_lr=original['final_lr'])


def validate(recipe):
    from .recipe import validate as validate_recipe
    parent = dict(recipe)
    change = parent.pop(KEY)
    validate_recipe(parent)
    if change != settings(parent, change['parent_step'], change['parent_replica_hash']):
        raise ValueError('Invalid lower learning-rate schedule or parent recipe')
    return parent


def for_checkpoint(metadata, expected_parent):
    saved = metadata['recipe']
    if (metadata['tokens'] != metadata['step'] * tokens_per_update(saved)
            or fingerprint(saved) != metadata['v2_contract']['recipe']):
        raise ValueError('Checkpoint counters or recipe identity differ')
    if KEY in saved:
        if validate(saved) != expected_parent or metadata['tokens'] < saved[KEY]['start_tokens']:
            raise ValueError('Saved lower-LR run has a different parent or position')
        return saved
    if saved != expected_parent:
        raise ValueError('Lower LR requires the existing 80B pretraining recipe')
    recipe = copy.deepcopy(saved)
    recipe[KEY] = settings(saved, metadata['step'], metadata['replica_hash'])
    return recipe


def rate(tokens, recipe):
    change = recipe[KEY]
    start, bend, end = (change[k] for k in ('start_tokens', 'transition_end_tokens', 'end_tokens'))
    if tokens <= start:
        return original_rate(tokens, {k: v for k, v in recipe.items() if k != KEY})
    if tokens < bend:
        fraction = (tokens - start) / (bend - start)
        return change['start_lr'] + (change['target_lr'] - change['start_lr']) * fraction
    if tokens >= end:
        return change['final_lr']
    fraction = (tokens - bend) / (end - bend)
    return change['target_lr'] + (change['final_lr'] - change['target_lr']) * fraction


def phase(tokens, recipe):
    change = recipe[KEY]
    if tokens < change['transition_end_tokens']:
        return 'continuation-lower-lr-transition'
    return 'continuation-complete' if tokens >= change['end_tokens'] else 'continuation-lower-lr-decay'
