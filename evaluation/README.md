# Reproduce the public evaluation

Use the complete native MLX package on Apple Silicon. Install the inference and evaluation dependencies from the repository root. The benchmark datasets and NLTK English Punkt tables are fetched on the first run. The release records dataset revisions and evaluator source hashes in [input_manifest.json](input_manifest.json) and [vendor/ifeval/source.json](vendor/ifeval/source.json).

```bash
python -m pip install -r requirements.txt -r evaluation/requirements.txt
python scripts/verify_results.py
python evaluation/run.py choices --output evaluation-output/choices
python evaluation/run.py ifeval --output evaluation-output/ifeval
```

The source checkout can use the matching weight file through `--weights /path/to/model.safetensors`. Add `--limit 3` for a small test of either runner. Reusing the same output directory resumes from saved rows with the same protocol. The output reports distinguish full runs from subsets. `--frozen-data /path/to/fixtures` accepts an existing saved benchmark snapshot with the exact Arrow and JSON bytes listed in the manifest. Without it the runner loads the pinned Hub revisions and checks the row counts, plus the SHA-256 of the canonical IFEval input JSON.

## Multiple choice

The released measurements use ARC Easy and ARC Challenge test, PIQA validation, and HellaSwag validation. Scoring uses FP32 MLX reference operators with no few-shot examples or chat serialization. Raw accuracy selects the continuation with the highest summed log-likelihood. Normalized accuracy divides that sum by the length of the displayed choice in characters. The implementation follows the corresponding task prompt formats used by lm-evaluation-harness. The reported measurements came from the native runner. The per-question JSONL keeps scores, indices and decisions so the aggregates can be checked even without the model.

## IFEval

The dataset's pinned Hub configuration calls its only split `train`. These 541 prompts are held-out evaluation inputs for Solstice-2. Generation is greedy with an output cap of 1,024 tokens, no system message, no repetition penalty, and no prompt truncation. The bundled Google Research evaluator computes strict and loose scores separately with the same per-example random seed used in the recorded run. The runner checks accelerated prompt-lookup decoding against serial native generation on the first three available prompts before producing new outputs.

Prompt accuracy requires every instruction on a prompt to pass. Instruction accuracy counts each of the 834 instructions individually. The recorded run reached its output cap on 125 prompts. The release includes row-indexed pass flags. Running the evaluator produces fresh generations from prompts fetched from the pinned upstream revision.

The short-chat, blind revision, and coding summaries describe internal checks for the release checkpoint. Checkpoint selection used a separate development set. The underlying private review questions stay in the research workspace.
