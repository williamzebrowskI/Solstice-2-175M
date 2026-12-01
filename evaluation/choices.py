"""Prompt construction and MLX likelihood kernels from the recorded choice scorer."""
import math
import re


def example(task, doc):
    if task.startswith('arc_'):
        return ('Question: ' + doc['question'] + '\nAnswer:',
                doc['choices']['text'], doc['choices']['label'].index(doc['answerKey']))
    if task == 'piqa':
        return ('Question: ' + doc['goal'] + '\nAnswer:',
                [doc['sol1'], doc['sol2']], int(doc['label']))
    if task == 'hellaswag':
        def clean(text):
            text = text.strip().replace(' [title]', '. ')
            return re.sub(r'\[.*?\]', '', text).replace('  ', ' ')
        context = doc['activity_label'] + ': ' + doc['ctx_a'] + ' ' + doc['ctx_b'].capitalize()
        return clean(context), [clean(text) for text in doc['endings']], int(doc['label'])
    raise ValueError('Unknown task: ' + task)


def pair_tokens(tokenizer, context, choice, max_length):
    trailing = len(context) - len(context.rstrip())
    if trailing:
        continuation = context[-trailing:] + ' ' + choice
        context = context[:-trailing]
    else:
        continuation = ' ' + choice
    prefix = tokenizer.encode(context)
    joint = tokenizer.encode(context + continuation)
    if not prefix or joint[:len(prefix)] != prefix:
        raise ValueError('Tokenizer boundary mismatch; do not silently mis-score an answer')
    answer = joint[len(prefix):]
    if not answer or len(answer) > max_length:
        raise ValueError('Answer cannot be scored within the checkpoint context window')
    # At most max_length input tokens + the final token being predicted.
    removed = max(0, len(joint) - (max_length + 1))
    return joint[removed:], len(prefix) - removed, removed


def predictions(scores, choices):
    if any(not math.isfinite(score) for score in scores) or any(not text for text in choices):
        raise ValueError('Non-finite scores or empty choices')
    raw = max(range(len(scores)), key=lambda i: scores[i])
    normalized = max(range(len(scores)), key=lambda i: scores[i] / len(choices[i]))
    return raw, normalized


def score_choices(runner, context, choices):
    """Score right-padded answer sequences together, excluding all padding.

    Causal attention prevents trailing padding from affecting real tokens.
    Each row retains its own continuation boundary and truncation count.
    """
    if not choices:
        return []
    mx = runner.mx
    pairs = [pair_tokens(runner.tokenizer, context, choice, runner.config['context_limit']) for choice in choices]
    totals, caches = [0.0] * len(pairs), None
    input_length = max(len(tokens) - 1 for tokens, _, _ in pairs)
    chunk = 128
    try:
        for start in range(0, input_length, chunk):
            stop = min(start + chunk, input_length)
            rows = []
            for tokens, _, _ in pairs:
                row = tokens[:-1][start:stop]
                rows.append(row + [0] * (stop - start - len(row)))
            ids = mx.array(rows, dtype=mx.int32)
            logits, next_caches = runner.model.logits(ids, caches=caches)
            scores = []
            for index, (tokens, prefix_length, _) in enumerate(pairs):
                first = max(start, prefix_length - 1)
                end = min(stop, len(tokens) - 1)
                if first >= end:
                    continue
                selected = logits[index, first - start:end - start, :].astype(mx.float32)
                targets = mx.array(tokens[first + 1:end + 1], dtype=mx.int32)
                target_logits = mx.take_along_axis(selected, targets[:, None], axis=-1)[:, 0]
                score = (target_logits - mx.logsumexp(selected, axis=-1)).sum()
                scores.append((index, score))
                del selected, targets, target_logits, score
            mx.eval(next_caches, [score for _, score in scores])
            for index, score in scores:
                totals[index] += float(score.item())
            del scores
            caches = next_caches
            del logits, ids, next_caches
        if any(not math.isfinite(total) for total in totals):
            raise ValueError('Non-finite likelihood')
        return [(total, pair[2]) for total, pair in zip(totals, pairs)]
    finally:
        caches = None
        mx.clear_cache()
