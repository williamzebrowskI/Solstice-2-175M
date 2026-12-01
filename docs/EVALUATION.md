# Solstice-2-175M evaluation

The evaluations used the Solstice-2-175M weight file with SHA-256 `ac5dfb8ff92fac5c89b2f3f8fb7f962b19654e65363a1b9eaa7f599e80ef9cfa`. The evaluation receipts bind results to that export. [Machine-readable summary](../results/public/summary.json) · [Evaluation runner](../evaluation/README.md).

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
| ARC Easy | 61.20 / 56.78 | 69.82 / 69.65 | 62.58 / 62.33 | 56.65 / 55.43 |
| ARC Challenge | 26.45 / 29.86 | 36.60 / 39.76 | 29.35 / 30.89 | 26.02 / 29.52 |
| PIQA | 67.14 / 67.52 | 70.02 / 70.18 | 66.49 / 66.21 | 64.53 / 64.09 |
| HellaSwag | 33.99 / 41.08 | 34.77 / 42.04 | 32.85 / 39.40 | 30.55 / 33.94 |

Values are raw / character-normalized accuracy in percent. The pretraining comparison describes this fine-tuning run as a whole. The comparison with prior releases also includes differences in training data and post-training recipes. Fine-tuning used labeled ARC Easy and PIQA training examples. Research iterations also used benchmark feedback. The score changes describe the recorded evaluation splits and support limited claims about generalization outside them. [Training and split details](DATA.md) · [Choice scoring receipt](../results/public/choices/results.json).

## IFEval

The model generated responses using the native SFT chat template and greedy decoding, with no system prompt, no repetition penalty and a 1,024-token output cap. All 541 prompts and 834 instructions were scored. Of these prompts, 102 hit the output cap and none hit the context limit. The output-capped cases remain in the reported metrics. Prompt accuracy requires every instruction in a prompt to pass. Instruction accuracy counts each individual constraint. The strict and loose checks use the corresponding implementations in the pinned Google evaluator. [Dataset revision](https://huggingface.co/datasets/google/IFEval/commit/966cd89545d6b6acfd7638bc708b98261ca58e84) · [Google evaluator source](https://github.com/google-research/google-research/tree/83f1e7b59e762648c953de751d31f75720683622/instruction_following_eval).

| Measure | Solstice-2 count | Solstice-2-175M | Solstice-1-175M | OpenSML-150M |
| --- | ---: | ---: | ---: | ---: |
| Strict prompt accuracy | 112 / 541 | 20.70% | 17.93% | 15.16% |
| Strict instruction accuracy | 280 / 834 | 33.57% | 30.10% | 25.30% |
| Loose prompt accuracy | 117 / 541 | 21.63% | 19.22% | 15.71% |
| Loose instruction accuracy | 291 / 834 | 34.89% | 32.49% | 25.78% |

The Solstice-1 model card also reports native 1,024-token IFEval scoring. OpenSML-150M used a different chat format and a 1,280-token output cap. [Solstice-1-175M](https://huggingface.co/OpenSML/Solstice-1-175M) · [OpenSML-150M](https://huggingface.co/OpenSML/OpenSML-150M) · [IFEval receipt](../results/public/ifeval/results.json).

## Short-answer and conversation checks

The model passed 115 of 180 objective internal chat cases, or 63.89%. All 180 responses stopped naturally and none triggered the automated repetition check in that panel. The panel rewards short checkable answers and measures a different behavior from open-ended conversation.

| Internal blind review | Fully usable conversations |
| --- | ---: |
| Social turns | 0 / 10 |
| First drafts | 2 / 10 |
| Revisions | 3 / 10 |
| Overall for these three groups | 5 / 30 |

The same blind panel compared Solstice-2 with an earlier internal model and recorded 4 preferences for Solstice-2, 13 for the earlier model and 13 ties. Additional internal checks yielded 0 of 8 fully usable direct replies and 1 of 6 fully usable everyday tasks. The release presents these private panels as aggregates.

Observed failure modes include reversing the speaker and recipient, repeating quoted news as the user's own news, dropping a key fact while changing a detail, and producing a fluent but incorrect answer. This small internal comparison measures behavior on its specific prompts and rubric. A broader study would be needed to assess chat quality, preference and safety.
