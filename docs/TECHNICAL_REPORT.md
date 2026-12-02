# Solstice-2-175M technical report

## Release identity

Solstice-2-175M is the merged FP32 export of the coding repair fine-tune. It starts from the balanced revision checkpoint, which started from the first supervised fine-tune of the final 80B model. The 80B run continued the pretrained checkpoint at 42,001,367,040 tokens. Solstice-1's subsequent chat fine-tuning belongs to a separate branch. [Release lineage](../provenance/LINEAGE.json).

| Artifact | SHA-256 |
| --- | --- |
| Solstice-2-175M merged FP32 weights | `db9819fbef60c3bcd5869bed7a1fa1897d09021f5dad6be598e2ed23472586c2` |
| Balanced revision parent | `262ffe66533226fe4d9b7455eea24d016a24a1588d7dba758d02c866a8089c50` |
| First supervised fine-tune | `ac5dfb8ff92fac5c89b2f3f8fb7f962b19654e65363a1b9eaa7f599e80ef9cfa` |
| 80B pretrained FP32 parent | `54d1827529b1e0f3d20cfd3657abf9dbdc5b2cf0861c1bce7c4c9daf7f39978c` |
| Tokenizer fingerprint | `1194292c6d906ac19e6f01c6ad2b42825143fad426a22aa8856d903776701ecb` |

## Model

The decoder-only Transformer has 44 blocks, residual width 576, and SwiGLU width 1,536. Grouped-query attention uses 9 query heads and 3 key/value heads at head dimension 64. The architecture uses RMSNorm, Q/K normalization, rotary positional embeddings and tied input/output embeddings. It has 174,202,432 parameters and a 32,000-token byte-level BPE tokenizer. Serialized history and generation share a 2,048-token context.

## Pretraining from 42B to 80B

Pretraining used five Apple Silicon workers with MLX. The continuation kept the architecture and tokenizer and resumed the training state. Each update processed 131,072 token positions from 2,048-token sequences with four accumulation steps and an aggregate microbatch of 16. The AdamW settings were betas 0.9 and 0.95, weight decay 0.1, epsilon 1e-8, and gradient clipping at 1.0. Compute used BF16 with FP32 optimizer masters. The pretrained FP32 parent was exported from those masters.

| Event | Update | Processed token positions |
| --- | ---: | ---: |
| Resume from the 42B pretrained endpoint | 320,445 | 42,001,367,040 |
| Start of lower learning-rate transition | 423,319 | 55,485,267,968 |
| Final pretrained checkpoint | 610,352 | 80,000,057,344 |

The continuation added 37,998,690,304 processed token positions. It began at a learning rate of 1e-5 and warmed up to 5e-5 over approximately 250M tokens. At 55.485B tokens the rate was approximately 3.598e-5. It transitioned to 2e-5 over about 100M tokens, then decayed linearly to 1e-5. The fixed held-out prose loss was 2.83563 at the start and 2.82409 at the final checkpoint. The source-specific losses moved in different directions, as shown below. Checkpoint 610,352 was the scheduled endpoint.

| Held-out source | At 42B | At 80B |
| --- | ---: | ---: |
| Web prose | 2.87000 | 2.84364 |
| DCLM-Edu | 2.93519 | 2.89659 |
| Wikipedia | 2.39598 | 2.54226 |
| Aggregate prose | 2.83563 | 2.82409 |

The configured continuation mix allocated 80% of tokens to prose, 15% to Python and 5% to SQL. After the Wikipedia stream reached its end, FineWeb-Edu and DCLM-Edu absorbed its prose share. [Sources, revisions, and allocation](DATA.md).

## Post-training

The first supervised fine-tuning run started from the final pretrained weights. It combined gold-answer likelihood and multiple-choice ranking, assistant-only conversation and instruction supervision, and paired revision examples. Agreement-filtered distribution-matching losses used reference checkpoints for selected targets.

LoRA ran across all 44 blocks with attention rank 32 and alpha 64, feed-forward rank 16 and alpha 32, and zero adapter dropout. The chat boundary token rows with IDs 2 and 3 were also trainable. The peak learning rate was 1e-4, with an 8% linear warmup and cosine decay to 1.6e-5 over 3,020 fine-tuning steps. The first-stage weights merge the learned updates into the original FP32 pretrained parent.

The retained curriculum included reading and science tasks, grounded responses, short dialogue, and revisions. This run added 1,280 checked SmolTalk instruction examples and 640 unique human-ranked OpenAssistant conversation threads. Each selected OpenAssistant thread was presented twice and only its final assistant reply contributed to the supervised loss on those rows.

## How we selected the release checkpoint

The checkpoint decision used a fixed composite development panel of choice accuracy, dialogue behavior, draft completion, and instruction checks. The score is a weighted selection statistic.

| Fine-tuning steps | Development composite |
| --- | ---: |
| 2,420 | 0.47771 |
| 2,730 | 0.48519 |
| 3,020 | **0.53531** |

The first-stage checkpoint at 3,020 updates scored highest on that development panel and became the parent for the balanced revision stage.

The second stage used 240 revisions, 120 checked instruction tasks, 60 chat examples, and 120 train-split answer continuations. Dates, times, locations, quantities, and ownership each received 48 revision examples. An intermediate experimental checkpoint supplied 165 verified greedy answers and 41 verified sampled answers. Another 34 answers were authored and checked against the requested edit. The intermediate checkpoint contributed labels while initialization came from the first supervised fine-tune.

The second stage trained attention LoRA with rank 8 and alpha 8 in the final 16 layers, with a peak learning rate of 3.5e-5 and a final rate of 1e-5. The loss combined final-assistant-turn cross-entropy with forward KL to the first fine-tune on train-split continuations. At update 60, correct responses on the fixed development set reached 49 of 64, up from 38 for the parent. [Balanced revision selection record](../results/selection/balanced_revision.json)

The third stage started from the merged balanced revision weights and replayed that stage’s full training mix. It added 120 direct coding examples and 120 corrections, split evenly between Python and SQLite. A Python assertion suite or read-only SQLite fixtures verified each target and confirmed that the flawed drafts failed. Each coding reply received 0.65 times the loss weight of a general reply. Forward KL to the balanced model on 120 training continuations kept a weight of 2. [Data provenance](DATA.md#coding-repair-stage) · [Training plan](../configs/sft/code-repair-plan.json)

The third stage used rank 8 and alpha 8 attention LoRA in the final 16 layers. The learning rate peaked at 2.5e-5 and decayed to 7e-6. Update 60 answered 60 of 88 development prompts correctly, up from 49 for the parent, and ended naturally on 87. We merged the adapters into FP32 weights and ran the full benchmarks on that export. [Release selection record](../results/selection/code_repair.json) · [Evaluation protocol and limits](EVALUATION.md)
