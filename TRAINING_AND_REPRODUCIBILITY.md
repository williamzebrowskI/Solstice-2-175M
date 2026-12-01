# Training and reproducibility

## Lineage and records

The parent was the final pretrained checkpoint at update 610,352, which processed 80,000,057,344 token positions. The release is the merged FP32 export of one mixed supervised fine-tuning run from that parent. We selected the fine-tuned checkpoint before running the full benchmarks. [Exact lineage and hashes](provenance/LINEAGE.json) · [Training records](training/SNAPSHOTS.json).

The release records source dataset identifiers and revisions, pretraining schedules and validation summaries, adapter settings, and aggregate fine-tuning and evaluation results. The training archive is a record of the run. Recreating it requires the original streamed data state, retained preparation inputs, reference models for distillation, and matching software. Raw corpora, optimizer state, intermediate weights, and private evaluation material are excluded.

## What can be reproduced from the package

- Verify package checksums and the exact checkpoint identity. [Packaging](PACKAGING_VERIFICATION.json).
- Run deterministic greedy inference with the released weights, tokenizer, and documented native chat format. [Run guide](RUN_GUIDE.md).
- Recreate the public evaluation inputs from their pinned sources using the recorded split definitions. Compare the resulting scores with the saved aggregates. [Evaluation protocol](docs/EVALUATION.md).

Native runtime and accelerator versions can affect floating-point behavior. Record the software version, precision, tokenizer fingerprint and weight hash when reporting reproduced results.
