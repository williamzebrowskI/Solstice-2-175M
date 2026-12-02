# Run Solstice-2-175M

Use Python 3.11 on Apple Silicon macOS. The package includes the native MLX runner, pinned dependencies, and the original tokenizer. The exact verification environment is recorded in [PACKAGING_VERIFICATION.json](PACKAGING_VERIFICATION.json). Inference runs locally once the package and its dependencies are installed.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub
hf download OpenSML/Solstice-2-175M --local-dir Solstice-2-175M
cd Solstice-2-175M
python -m pip install -r requirements.txt
python scripts/verify_package.py
python inference.py --prompt "Name the largest continent. Give just the name." --max-new-tokens 64 --json
python inference.py --interactive
```

The Hugging Face account used by `hf` needs access to the model repository. In a GitHub source checkout, use `python scripts/verify_package.py --source-only` to validate the source package, then download the matching `model.safetensors` from Hugging Face if you want to run inference. The source checkout keeps weights outside Git history. The runner checks their SHA-256 against `config.json`.

```bash
hf download OpenSML/Solstice-2-175M model.safetensors --local-dir .
python inference.py --prompt "Write a short reminder to bring a notebook."
```

## Conversation history

Interactive mode keeps previous complete turns. Use `/reset` to clear the conversation and `/quit` to exit. The serialized prompt, prior turns, and requested generation share the 2,048-token context. The runner rejects requests that exceed this limit.

For scripted conversations, pass a JSON list of message objects with `--messages-file`. Each object has a `role` and `content`. The first message may use the system role. User and assistant turns alternate and the final role must be user. See the [example conversation](docs/EXAMPLES.md#two-turn-revision).

## Generation settings

The default temperature is zero for greedy decoding. Use `--temperature 0.6 --seed 2026` for sampling. `--max-new-tokens` sets the output budget, and `--json` prints the model reply and inference metadata. Greedy decoding without a system prompt matches the generation strategy used in the evaluation package.

For greetings and short questions, try this optional instruction in the local playground's **Prompt prefix** setting or as the first system message in a scripted chat.

> Use clear, natural English with standard spelling and punctuation. Reply to greetings with a friendly greeting. Give a direct answer to each question.

Stop reasons include `turn_end`, `document_end`, `token_limit`, and `unexpected_structure`. A natural stop measures turn completion. Check the reply separately for accuracy and instruction adherence.

The native runner is the documented interface. See [package verification](PACKAGING_VERIFICATION.json) for the environment and checks associated with this package, and [evaluation](docs/EVALUATION.md) for the measured behavior.
