# Training and reproducibility

## Lineage and records

The final pretrained checkpoint processed 80,000,057,344 token positions at update 610,352.

| Stage | Started from | Selected update | Selection evidence |
| --- | --- | ---: | --- |
| 1. Mixed SFT | 80B pretrained base | 3,020 | 0.53531 on the weighted development panel |
| 2. Balanced revisions | Mixed SFT merged FP32 weights | 60 | 49 of 64 correct on the revision and instruction development set |
| 3. Coding repair | Balanced revision merged FP32 weights | 60 | 60 of 88 correct on the expanded development set |

We reproduced the full benchmarks on the merged FP32 export from Coding repair. [Exact lineage and hashes](provenance/LINEAGE.json) · [Training records](training/SNAPSHOTS.json)

The release records source dataset identifiers and revisions, pretraining schedules and validation summaries, adapter settings, and aggregate fine-tuning and evaluation results. The training archive is a record of the run. Recreating it requires the original streamed data state, retained preparation inputs, reference models for distillation, and matching software. Raw corpora, optimizer state, intermediate weights, and private evaluation material are excluded.

## What can be reproduced from the package

- Verify package checksums and the exact checkpoint identity. [Packaging](PACKAGING_VERIFICATION.json).
- Run deterministic greedy inference with the released weights, tokenizer, and documented native chat format. [Run guide](RUN_GUIDE.md).
- Recreate the public evaluation inputs from their pinned sources using the recorded split definitions. Compare the resulting scores with the saved aggregates. [Evaluation protocol](docs/EVALUATION.md).

Native runtime and accelerator versions can affect floating-point behavior. Record the software version, precision, tokenizer fingerprint and weight hash when reporting reproduced results.
