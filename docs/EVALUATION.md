# Solstice-2-175M evaluation

The evaluations used the Solstice-2-175M weight file with SHA-256 `db9819fbef60c3bcd5869bed7a1fa1897d09021f5dad6be598e2ed23472586c2`. The evaluation receipts bind results to that export. [Machine-readable summary](../results/public/summary.json) · [Evaluation runner](../evaluation/README.md).

## Multiple-choice tasks

The native FP32 MLX evaluator scored answer continuations zero-shot using task-specific prompt formats. It summed each continuation's token log-likelihoods for `acc`, and divided that sum by the choice's length in characters for `acc_norm`. It used no chat template and recorded zero context-truncated choices. The evaluator uses lm-evaluation-harness-style prompts, with independent implementation and results.

| Task | Dataset and config | Evaluation split | Items | Pinned revision |
| --- | --- | --- | ---: | --- |
| ARC Easy | [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc), ARC-Easy | test | 2,376 | `210d026faf9955653af8916fad021475a3f00453` |
| ARC Challenge | [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc), ARC-Challenge | test | 1,172 | `210d026faf9955653af8916fad021475a3f00453` |
| PIQA | [baber/piqa](https://huggingface.co/datasets/baber/piqa) | validation | 1,838 | `142f6d7367fd9877f0fb3b5734ea6a545f54cdd1` |
| HellaSwag | [Rowan/hellaswag](https://huggingface.co/datasets/Rowan/hellaswag) | validation | 10,042 | `218ec52e09a7e7462a5400043bb9a69a41d06b76` |

| Task | 80B pretrained parent | Solstice-2-175M | Solstice-1-175M | OpenSML-150M |
| --- | ---: | ---: | ---: | ---: |
| ARC Easy | 61.20 / 56.78 | 69.44 / 69.28 | 62.58 / 62.33 | 56.65 / 55.43 |
| ARC Challenge | 26.45 / 29.86 | 36.77 / 39.16 | 29.35 / 30.89 | 26.02 / 29.52 |
| PIQA | 67.14 / 67.52 | 70.13 / 70.02 | 66.49 / 66.21 | 64.53 / 64.09 |
| HellaSwag | 33.99 / 41.08 | 34.69 / 42.30 | 32.85 / 39.40 | 30.55 / 33.94 |

Values are raw / character-normalized accuracy in percent. The pretraining comparison covers all three fine-tuning stages. The comparison with prior releases also includes differences in training data and post-training recipes.

| Stage | Training exposure relevant to these evaluations |
| --- | --- |
| 1. Mixed SFT | Included 1,200 labeled ARC Easy and 4,320 labeled PIQA training examples. |
| 2. Balanced revisions | Used 120 train-split continuations to match Mixed SFT predictions. |
| 3. Coding repair | Replayed those continuations to match Balanced revisions predictions. |

Research iterations also used benchmark feedback. The score changes describe the recorded evaluation splits and support limited claims about generalization outside them. [Training and split details](DATA.md#training-data-by-stage) · [Choice scoring receipt](../results/public/choices/results.json)

## IFEval

The model generated responses using the native SFT chat template and greedy decoding, with no system prompt, no repetition penalty and a 1,024-token output cap. All 541 prompts and 834 instructions were scored. Of these prompts, 125 hit the output cap and none hit the context limit. The output-capped cases remain in the reported metrics. Prompt accuracy requires every instruction in a prompt to pass. Instruction accuracy counts each individual constraint. The strict and loose checks use the corresponding implementations in the pinned Google evaluator. [Dataset revision](https://huggingface.co/datasets/google/IFEval/commit/966cd89545d6b6acfd7638bc708b98261ca58e84) · [Google evaluator source](https://github.com/google-research/google-research/tree/83f1e7b59e762648c953de751d31f75720683622/instruction_following_eval).

| Measure | Solstice-2 count | Solstice-2-175M | Solstice-1-175M | OpenSML-150M |
| --- | ---: | ---: | ---: | ---: |
| Strict prompt accuracy | 117 / 541 | 21.63% | 17.93% | 15.16% |
| Strict instruction accuracy | 285 / 834 | 34.17% | 30.10% | 25.30% |
| Loose prompt accuracy | 124 / 541 | 22.92% | 19.22% | 15.71% |
| Loose instruction accuracy | 301 / 834 | 36.09% | 32.49% | 25.78% |

The Solstice-1 model card also reports native 1,024-token IFEval scoring. OpenSML-150M used a different chat format and a 1,280-token output cap. [Solstice-1-175M](https://huggingface.co/OpenSML/Solstice-1-175M) · [OpenSML-150M](https://huggingface.co/OpenSML/OpenSML-150M) · [IFEval receipt](../results/public/ifeval/results.json).

The coding repair stage improved all four IFEval measures from the balanced revision checkpoint. Loose prompt accuracy rose by 0.92 percentage points. Each raw and normalized multiple-choice score was within 0.35 points of the balanced checkpoint.

## Revision and conversation checks

The release passed 108 of 180 objective short-answer checks on the same panel where the first fine-tune passed 115 and the balanced checkpoint passed 106. Across all 192 prompts, including 12 open-ended prompts, 190 replies were nonempty, ended naturally, and passed the automatic repetition check. A clean ending alone says little about answer quality.

| Internal check | First fine-tune | Intermediate revision trial | Balanced revision | Release |
| --- | ---: | ---: | ---: | ---: |
| Blind review of usable revisions | 18 / 50 | 28 / 50 | 22 / 50 | 25 / 50 |
| Exact revision checks on held-out scenarios | 21 / 40 | 20 / 40 | 29 / 40 | 33 / 40 |
| Ownership changes in those scenarios | 2 / 8 | 4 / 8 | 7 / 8 | 7 / 8 |
| Checked formatting tasks on held-out scenarios | 3 / 24 | 3 / 24 | 11 / 24 | 15 / 24 |

The fresh scenarios use task structures similar to the balanced stage’s training examples. The blind panel covers broader wording and scores whether a finished reply preserves the relevant facts, speaker, and intent. A reply can still retain a stale detail or drop a required fact. [Aggregate results](../results/public/summary.json) · [Blind review counts](../results/public/chat/blind_review.json).

## Coding checks

Python answers had to pass assertion tests. SQLite answers had to return the expected results over three read-only fixtures. Both required a natural end to the turn. The held-out direct and correction tasks share task structures with training, and the two sets use the same underlying cases where applicable. The 50-task MBPP panel measures transfer to a wider set of short functions.

| Task | Balanced revision | Release |
| --- | ---: | ---: |
| Direct Python | 3 / 30 | 12 / 30 |
| Direct SQLite | 2 / 30 | 6 / 30 |
| Python correction | 3 / 25 | 8 / 25 |
| SQLite correction | 6 / 30 | 16 / 30 |
| Python-50 | 2 / 50 | 5 / 50 |

The release still struggles with unfamiliar functions and queries, including some basic ones. [Aggregate coding checks](../results/public/coding.json)
