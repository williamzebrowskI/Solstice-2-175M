---
language:
- en
pipeline_tag: text-generation
library_name: mlx
tags:
- small-language-model
- text-generation
- conversational
- apple-silicon
- research
datasets:
- HuggingFaceTB/smollm-corpus
- HuggingFaceTB/dclm-edu
- HuggingFaceFW/finewiki
- hongliu9903/stack_edu_python
- hongliu9903/stack_edu_sql
- iNeil77/SynSQL-2.5M
- allenai/ai2_arc
- baber/piqa
- ehovy/race
- allenai/openbookqa
- allenai/sciq
- HuggingFaceTB/smol-smoltalk
- HuggingFaceTB/smoltalk
- OpenAssistant/oasst1
---

# Solstice-2-175M

**A 175M-parameter English language model continued to 80B pretraining tokens on Apple Silicon.**

William Zebrowski · OpenSML · Research preview

[Hugging Face model](https://huggingface.co/OpenSML/Solstice-2-175M) · [GitHub source](https://github.com/williamzebrowskI/Solstice-2-175M) · [Run guide](RUN_GUIDE.md) · [Technical report](docs/TECHNICAL_REPORT.md)

Solstice-2-175M continued the Solstice pretraining lineage from 42.001B to 80.000B tokens. It is intended for research on small language models, reproducible local inference, and evaluation.

| Property | Value |
| --- | --- |
| Parameters | 174,202,432, rounded to 175M |
| Architecture | 44-layer decoder-only Transformer, hidden width 576, SwiGLU width 1,536 |
| Attention | 9 query heads, 3 key/value heads, head dimension 64 |
| Position and normalization | RoPE, RMSNorm, Q/K normalization, tied token embeddings |
| Tokenizer | 32,000-token byte-level BPE |
| Context | 2,048 tokens including the serialized prompt, history, and generated reply |
| Pretraining endpoint | 80,000,057,344 processed token positions at update 610,352 |
| Inference weights | Merged FP32 safetensors and native MLX inference |

## Supervised fine-tuning

| Stage | Started from | Selected update | Training focus |
| --- | --- | ---: | --- |
| 1. Mixed SFT | 80B pretrained base | 3,020 | Reading, short dialogue, instructions, and revisions |
| 2. Balanced revisions | Mixed SFT | 60 | Editing and formatting, with dialogue and knowledge replay |
| 3. Coding repair | Balanced revisions | 60 | Direct Python and SQLite tasks and corrections after feedback, with replay |

## Benchmarks

Each cell shows **raw / character-normalized accuracy**, in percent. The full published evaluation split was used for each task.

| Benchmark | Solstice-2-175M | Solstice-1-175M | OpenSML-150M |
| --- | ---: | ---: | ---: |
| ARC Easy | **69.44 / 69.28** | 62.58 / 62.33 | 56.65 / 55.43 |
| ARC Challenge | **36.77 / 39.16** | 29.35 / 30.89 | 26.02 / 29.52 |
| PIQA | **70.13 / 70.02** | 66.49 / 66.21 | 64.53 / 64.09 |
| HellaSwag | **34.69 / 42.30** | 32.85 / 39.40 | 30.55 / 33.94 |

The first fine-tune included 1,200 ARC Easy training examples and 4,320 PIQA training examples. Each follow-up used 120 train-split answer continuations to preserve its starting model’s predictions. Final ARC scores use the test splits, and PIQA and HellaSwag use their validation splits. The evaluation report gives the split sizes, dataset revisions, and the 80B pretrained baseline. [Evaluation report](docs/EVALUATION.md)

| IFEval accuracy | Solstice-2-175M | Solstice-1-175M | OpenSML-150M |
| --- | ---: | ---: | ---: |
| Strict prompts | **21.63%** | 17.93% | 15.16% |
| Strict instructions | **34.17%** | 30.10% | 25.30% |
| Loose prompts | **22.92%** | 19.22% | 15.71% |
| Loose instructions | **36.09%** | 32.49% | 25.78% |

The native IFEval run used greedy generation and a 1,024-token output cap. It evaluated 541 prompts containing 834 instructions. The OpenSML-150M release used a different chat format and a 1,280-token cap.

[Reasoning comparison chart](docs/figures/benchmark-comparison.png) · [IFEval comparison chart](docs/figures/ifeval-comparison.png)

## Conversation behavior

The release produced **25 usable answers out of 50** in a blind revision review, up from 22 for the balanced revision checkpoint. It passed **33 of 40** additional revision checks, **15 of 24** formatting checks, and **108 of 180** scored short-answer tasks. It can still drop details, confuse the speaker and recipient, or repeat itself in open-ended explanations. [Evaluation details](docs/EVALUATION.md)

## Python and SQLite

On held-out scenarios resembling the training tasks, the release solved **12 of 30** direct Python tasks and **6 of 30** direct SQLite tasks. Given a flawed draft and feedback, it corrected **8 of 25** Python functions and **16 of 30** SQLite queries. It passed **5 of 50** on the broader Python panel. Check generated code and queries against your own tests. [Coding evaluation](docs/EVALUATION.md#coding-checks)

## Run locally

Use Python 3.11 and Apple Silicon macOS. With access to the model repository, download the package and use the native runner.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub
hf download OpenSML/Solstice-2-175M --local-dir Solstice-2-175M
cd Solstice-2-175M
python -m pip install -r requirements.txt
python scripts/verify_package.py
python inference.py --prompt "Name the largest continent. Give just the name." --max-new-tokens 64
python inference.py --interactive
```

## Documentation and terms

| File | Contents |
| --- | --- |
| [Technical report](docs/TECHNICAL_REPORT.md) | Architecture, pretraining continuation, fine-tuning, and checkpoint selection |
| [Data provenance](docs/DATA.md) | Source families, splits, filtering, and dataset terms |
| [Evaluation](docs/EVALUATION.md) | Methods, baselines, aggregate chat results, and limitations |
| [Inference examples](docs/EXAMPLES.md) | Runnable prompts and documented failure modes |
| [Training and reproducibility](TRAINING_AND_REPRODUCIBILITY.md) | Training records and what can be reproduced from the package |
| [Pretraining continuation chart](docs/figures/pretraining-continuation.png) | Held-out prose loss and learning rate from 42B to 80B |
| [Machine-readable benchmark summary](results/public/summary.json) | Aggregate results for this checkpoint |

The GitHub repository carries code, documentation, and release provenance. The Hugging Face package carries the merged weights and tokenizer for native inference. Author-controlled source code is available under [Apache-2.0](LICENSE). Weight distribution terms are subject to release authorization and review of upstream terms. See the [data notes](docs/DATA.md) and [source notice](SOURCE_NOTICE.md).
