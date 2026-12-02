# Training and reproducibility

## Lineage and records

The final pretrained checkpoint processed 80,000,057,344 token positions at update 610,352. A mixed supervised fine-tune followed. Its merged FP32 weights initialized the 60-update balanced revision stage. The balanced revision weights initialized the final coding repair stage. We selected the 60-update coding repair checkpoint on development checks and reproduced the full benchmarks on the merged FP32 export. [Exact lineage and hashes](provenance/LINEAGE.json) · [Training records](training/SNAPSHOTS.json)

The release records source dataset identifiers and revisions, pretraining schedules and validation summaries, adapter settings, and aggregate fine-tuning and evaluation results. The training archive is a record of the run. Recreating it requires the original streamed data state, retained preparation inputs, reference models for distillation, and matching software. Raw corpora, optimizer state, intermediate weights, and private evaluation material are excluded.

## What can be reproduced from the package

- Verify package checksums and the exact checkpoint identity. [Packaging](PACKAGING_VERIFICATION.json).
- Run deterministic greedy inference with the released weights, tokenizer, and documented native chat format. [Run guide](RUN_GUIDE.md).
- Recreate the public evaluation inputs from their pinned sources using the recorded split definitions. Compare the resulting scores with the saved aggregates. [Evaluation protocol](docs/EVALUATION.md).

Native runtime and accelerator versions can affect floating-point behavior. Record the software version, precision, tokenizer fingerprint and weight hash when reporting reproduced results.
