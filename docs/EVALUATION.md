# Solstice-2-175M evaluation

The evaluations used the Solstice-2-175M weight file with SHA-256 `262ffe66533226fe4d9b7455eea24d016a24a1588d7dba758d02c866a8089c50`. The evaluation receipts bind results to that export. [Machine-readable summary](../results/public/summary.json) · [Evaluation runner](../evaluation/README.md).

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
| ARC Easy | 61.20 / 56.78 | 69.78 / 69.19 | 62.58 / 62.33 | 56.65 / 55.43 |
| ARC Challenge | 26.45 / 29.86 | 36.43 / 39.42 | 29.35 / 30.89 | 26.02 / 29.52 |
| PIQA | 67.14 / 67.52 | 70.02 / 69.91 | 66.49 / 66.21 | 64.53 / 64.09 |
| HellaSwag | 33.99 / 41.08 | 34.66 / 42.18 | 32.85 / 39.40 | 30.55 / 33.94 |

Values are raw / character-normalized accuracy in percent. The pretraining comparison covers both fine-tuning stages. The comparison with prior releases also includes differences in training data and post-training recipes. The first fine-tune used labeled ARC Easy and PIQA training examples. The revision stage used training continuations for the frozen parent’s prediction-matching objective. Research iterations also used benchmark feedback. The score changes describe the recorded evaluation splits and support limited claims about generalization outside them. [Training and split details](DATA.md) · [Choice scoring receipt](../results/public/choices/results.json).

## IFEval

The model generated responses using the native SFT chat template and greedy decoding, with no system prompt, no repetition penalty and a 1,024-token output cap. All 541 prompts and 834 instructions were scored. Of these prompts, 135 hit the output cap and none hit the context limit. The output-capped cases remain in the reported metrics. Prompt accuracy requires every instruction in a prompt to pass. Instruction accuracy counts each individual constraint. The strict and loose checks use the corresponding implementations in the pinned Google evaluator. [Dataset revision](https://huggingface.co/datasets/google/IFEval/commit/966cd89545d6b6acfd7638bc708b98261ca58e84) · [Google evaluator source](https://github.com/google-research/google-research/tree/83f1e7b59e762648c953de751d31f75720683622/instruction_following_eval).

| Measure | Solstice-2 count | Solstice-2-175M | Solstice-1-175M | OpenSML-150M |
| --- | ---: | ---: | ---: | ---: |
| Strict prompt accuracy | 115 / 541 | 21.26% | 17.93% | 15.16% |
| Strict instruction accuracy | 283 / 834 | 33.93% | 30.10% | 25.30% |
| Loose prompt accuracy | 119 / 541 | 22.00% | 19.22% | 15.71% |
| Loose instruction accuracy | 299 / 834 | 35.85% | 32.49% | 25.78% |

The Solstice-1 model card also reports native 1,024-token IFEval scoring. OpenSML-150M used a different chat format and a 1,280-token output cap. [Solstice-1-175M](https://huggingface.co/OpenSML/Solstice-1-175M) · [OpenSML-150M](https://huggingface.co/OpenSML/OpenSML-150M) · [IFEval receipt](../results/public/ifeval/results.json).

Compared with the first Solstice-2 fine-tune, the balanced checkpoint improved all four IFEval measures. Normalized HellaSwag rose 0.14 percentage points. Normalized ARC Easy, ARC Challenge, and PIQA fell by 0.46, 0.34, and 0.27 points, respectively.

## Revision and conversation checks

The balanced checkpoint passed 106 of 180 objective short-answer checks. The first fine-tune passed 115 on the same panel. All 180 balanced-checkpoint answers ended naturally and none triggered the panel’s automatic repetition check.

| Internal check | First fine-tune | Intermediate revision trial | Balanced revision |
| --- | ---: | ---: | ---: |
| Blind review of usable revisions | 18 / 50 | 28 / 50 | 22 / 50 |
| Exact revision checks on held-out scenarios | 21 / 40 | 20 / 40 | 29 / 40 |
| Ownership changes in those scenarios | 2 / 8 | 4 / 8 | 7 / 8 |
| Checked formatting tasks on held-out scenarios | 3 / 24 | 3 / 24 | 11 / 24 |

The fresh scenarios use task structures similar to the balanced stage’s training examples. The blind panel covers broader wording and scores whether a finished reply preserves the relevant facts, speaker, and intent. A reply can still retain a stale detail or drop a required fact. [Aggregate results](../results/public/summary.json) · [Blind review counts](../results/public/chat/blind_review.json).
