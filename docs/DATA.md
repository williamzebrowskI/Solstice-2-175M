# Solstice-2-175M data provenance

## Pretraining

The 80B endpoint inherits the earlier Solstice pretraining lineage. This table records configured source weights at the start of the 42B-to-80B continuation. These are target weights for sampling, so the rows do not describe the realized token shares across the entire 80B lineage.

| Component | Configured share | Dataset and config | Pinned revision |
| --- | ---: | --- | --- |
| Filtered English web prose | 56% | [SmolLM-Corpus FineWeb-Edu deduplicated](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), `fineweb-edu-dedup` | `3ba9d605774198c5868892d7a8deda78031a781f` |
| Educational web prose | 16% | [DCLM-Edu](https://huggingface.co/datasets/HuggingFaceTB/dclm-edu) | `dbad8ad71224482740cd9c9d353591adbf62fe04` |
| English Wikipedia | 8% initially | [FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki), `en` | `8bd13e72e6a002407649b3e898535f42ceb1aeb9` |
| Python | 15% | [Stack-Edu Python](https://huggingface.co/datasets/hongliu9903/stack_edu_python) | `76eeb3eb59bbad948e4fbfae9f4e6159d6f8f376` |
| SQL | 5% | [Stack-Edu SQL](https://huggingface.co/datasets/hongliu9903/stack_edu_sql) with [SynSQL-2.5M](https://huggingface.co/datasets/iNeil77/SynSQL-2.5M) | `079ce8b93c0e83a767ee61af20b9de9931a7e07c` and `56fed46215366defbbc3d7d13064349bbd990a8f` |

All listed sources used their training split. DCLM-Edu and the Stack-Edu code sources had a minimum score of 3 in the recipe. After the remaining Wikipedia stream was consumed once, the web and DCLM streams divided the 80% prose share in the ratio 7:2. The data pipeline recorded filtering for duplicates, benchmark-looking code paths, invalid or low-quality code, oversized records and credential-like strings. Source repositories retain their own terms and notices. Public web data may carry biases and unrecognized duplicates. [Pretraining data record](../provenance/PRETRAINING_DATA.json).

## Supervised fine-tuning

| Source or task family | Role in training |
| --- | --- |
| [RACE](https://huggingface.co/datasets/ehovy/race), [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa), and [SciQ](https://huggingface.co/datasets/allenai/sciq) | 8,640 selected reading and science choice examples across the three training sets. SciQ also appears in grounded instruction tasks. |
| [ARC Easy](https://huggingface.co/datasets/allenai/ai2_arc) | 1,200 training examples. A separate 384-item development subset came from validation. Final reported evaluation uses the test split. |
| [PIQA](https://huggingface.co/datasets/baber/piqa) | 4,320 training examples. Another 384 disjoint training-split items served as internal development. Final reported evaluation uses the public validation split. |
| [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) and [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | Filtered dialogue and formatting examples. The final run used 1,280 SmolTalk `smol-constraints` training examples with programmatically checked rules and a separate 32-example development panel from the test split. |
| [OpenAssistant Conversations 1](https://huggingface.co/datasets/OpenAssistant/oasst1/commit/fdf72ae0827c1cda404aff25b6603abec9e3399b) | 640 short English threads from the training split. Review status, answer rank, quality and length filters guided selection. |
| Authored and carried-forward examples | Short answers grounded in supplied text, missing-information cases, editing, dialogue, and paired original and revised drafts. |

The run applied exact and normalized near-match filtering between tracked training and evaluation prompts. Earlier research used related model variants and benchmark feedback. Screening covers the tracked examples. Broader semantic overlap and exposure during pretraining remain unmeasured. [Fine-tuning data record](../provenance/SFT_DATA.json) · [Benchmark splits and protocol](EVALUATION.md).

## Training data by stage

| Stage | Training data | Checks and records |
| --- | --- | --- |
| 1. Mixed SFT | The reading, science, chat, and instruction sources listed above. | Tracked examples were screened for overlap with evaluation prompts. [Source counts and splits](../provenance/SFT_DATA.json) |
| 2. Balanced revisions | 240 verified edits across five equally represented skills, 120 authored and checked instruction tasks, 60 replayed dialogue examples, and 120 continuations from the first fine-tune’s training pools. The continuation objective matched its token predictions. | Verified model answers and authored references supplied supervision. Development and held-out checks used separate scenarios. [Data counts and fingerprints](../provenance/SFT_STAGE_2_DATA.json) |
| 3. Coding repair | Replayed the 540 examples from Balanced revisions and added 120 Python and 120 SQLite examples. Half asked for code directly. Half supplied a flawed draft and feedback. | Authored references passed Python assertions or SQLite checks over read-only fixtures. Flawed drafts failed. Development scenarios, held-out tasks, and the 50-question MBPP panel were separate from training. [Data counts and fingerprints](../provenance/SFT_STAGE_3_DATA.json) · [Coding checks](EVALUATION.md#coding-checks) |

## Source terms and redistribution

The RACE dataset card specifies non-commercial research use and includes restrictions on commercial use of contexts and derived data. The SciQ dataset card records CC BY-NC 3.0. These terms are material to reviewing distribution of the weights and downstream use. [RACE licensing information](https://huggingface.co/datasets/ehovy/race#licensing-information) · [SciQ dataset card](https://huggingface.co/datasets/allenai/sciq).

The author-controlled source code and the weights are separate artifacts with separate terms. The package documents source identifiers and aggregate counts. Raw training examples, conversational source rows, and private evaluation prompts are excluded. Consult the pinned upstream versions and terms before reconstructing any training set.
