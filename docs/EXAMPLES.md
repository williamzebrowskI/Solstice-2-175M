# Inference examples

Use the supplied native runner on Apple Silicon macOS. The examples cover short answers, a sentence constraint, a two-turn revision, and common errors in Python and SQL.

## Short answer and grounding

```bash
python inference.py --prompt "Name the largest continent. Give just the name." --max-new-tokens 32 --json
python inference.py --prompt "A blue mug is on the top shelf and a red mug is on the bottom shelf. What color is the mug on the bottom shelf? Give just the color." --max-new-tokens 32 --json
python inference.py --prompt "Explain how a bookmark helps, in one sentence." --max-new-tokens 48 --json
```

| Request | Recorded greedy answer | Assessment |
| --- | --- | --- |
| Name the largest continent | The largest continent is the world's landmass. | Incorrect. The expected answer is “Asia.” |
| Give the color of the mug on the bottom shelf | red | Correct |
| Explain how a bookmark helps in one sentence | A bookmark helps you keep track of your reading. It keeps you organized and helps you find the right book at the right time. | Two sentences |

All three runs stopped at an end-of-turn token. [Recorded output and inference metadata](../results/public/examples.json).

## Two-turn revision

Save this example as `messages.json`.

```json
[
  {"role":"user","content":"Write a sign saying the book sale starts at 10 in the foyer."},
  {"role":"assistant","content":"The book sale starts at 10 in the foyer."},
  {"role":"user","content":"Change the start time to noon. Give me the whole sign again."}
]
```

```bash
python inference.py --messages-file messages.json --max-new-tokens 64 --json
```

The recorded answer was “The book sale starts at noon.” It updated the time and omitted the foyer. A usable answer keeps the book sale and foyer while replacing 10 with noon. The example supplies the first assistant message so the revision can be tested with fixed history.

## Coding examples

When asked to count how often 2 occurs in a list, the model returned `len(items)`, which counts every item. On a SQLite follow-up asking it to count rows per visitor, it repeated the draft query using `SUM(minutes)`. Both examples reached a natural end of turn. Check functional correctness separately, including responses that look like valid code. [Recorded coding examples](../results/public/examples.json) · [Held-out coding scores](EVALUATION.md#coding-checks)

## Observed failure modes

In the internal review, the model sometimes wrote from the wrong person's perspective when responding to someone else's good news. It also sometimes retained an old quantity or dropped an object from a revised message. Evaluate both the literal facts and the conversational intent when using the model to draft or revise text. [Internal aggregate results](EVALUATION.md#revision-and-conversation-checks).
