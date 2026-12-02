"""Standard DPO: summed final-completion log probabilities, frozen reference."""
import math
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from sft.data import serialize, shifted


def completion(tokenizer, messages, *, complete=True):
    ids, _ = serialize(tokenizer, messages)
    prefix, _ = serialize(tokenizer, messages[:-1], generation=True)
    if not np.array_equal(ids[:len(prefix)], prefix):
        raise ValueError('Preference prefix differs')
    mask = np.arange(len(ids)) >= len(prefix)
    if not complete:mask[-2:]=False  # Captured negative prefix: no invented EOS.
    return shifted(ids, mask)


def batch(tokenizer, pairs, max_length):
    # Interleaved chosen/rejected; mask ALL prompt/history tokens, including
    # earlier assistant turns. Keep true turn_end + document_end targets.
    for pair in pairs:
        if pair['chosen'][:-1]!=pair['rejected'][:-1]:raise ValueError('DPO requires the identical prompt')
    sequences = [completion(tokenizer, p[key],complete=(key=='chosen' or p.get('rejected_complete',True)))
                 for p in pairs for key in ('chosen', 'rejected')]
    length = max(len(x) for x, _ in sequences)
    if length > max_length:
        raise ValueError('DPO never truncates a prompt or completion')
    length = min(max_length, max(16, 2**math.ceil(math.log2(length))))
    x = np.zeros((len(sequences), length), np.int32)
    y = np.full_like(x, -100)
    for i, (a, b) in enumerate(sequences):
        x[i, :len(a)] = a; y[i, :len(b)] = b
    return mx.array(x), mx.array(y)


def logps(model, x, y):
    losses = model(x, targets=y)['token_loss'].astype(mx.float32)
    return -(losses * (y != -100)).sum(axis=1).reshape(-1, 2)


def loss_from_logps(policy, reference, beta):
    ref = mx.stop_gradient(reference)
    rewards = beta * (policy - ref)
    margin = rewards[:, 0] - rewards[:, 1]
    return mx.logaddexp(mx.zeros_like(margin), -margin).mean()


def backward(model, beta, *, compile_one=True):
    # Reference scores are computed outside the policy autodiff closure.
    one=nn.value_and_grad(model, lambda x, y, ref: loss_from_logps(logps(model, x, y), ref, beta))
    return mx.compile(one,inputs=[model.state],outputs=[model.state]) if compile_one else one
