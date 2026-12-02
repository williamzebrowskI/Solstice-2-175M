"""Train a small supervised revision adapter with chat and knowledge replay."""

from collections import Counter
import importlib.util
import math
import sys

from sml_v1.common import atomic_json, file_sha256, lock
from .solstice2_dpo_trial import ADAPTER_IMPL, evaluate
from .solstice2_revision_probe import MAX_TOKENS, RELEASE, WEIGHT_SHA256
from .solstice2_mixed_sft_data import CURRICULUM, OUTPUT, SEED, canonical, prepare

DEPTH = 16
RANK = 4
PEAK_LR = 2.5e-5
FINAL_LR = 8e-6
CHECKPOINTS = (16, 32, 48, 64)
MAX_SEQUENCE = 384


def fit(*, output=OUTPUT, prepare_data=prepare, checkpoints=CHECKPOINTS, rank=RANK,
        peak_lr=PEAK_LR, final_lr=FINAL_LR, retention_weight=0., seed=SEED,
        stop_tolerance=1, grade_response=None, kind_loss_weights=None, initial_weights=None):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    import numpy as np

    from sft.data import learning_rate
    from sft.balanced_tasks import check
    from .objective import completion
    sys.path[:0] = [str(RELEASE), str(RELEASE / "evaluation")]
    from choices import pair_tokens
    from inference import ChatModel
    from inference_native.model import TransformerConfig, TransformerLM

    chat = ChatModel()
    if chat.config["weight_sha256"] != WEIGHT_SHA256:
        raise ValueError("Unexpected release weights")
    parent_sha256 = WEIGHT_SHA256
    weights_path = RELEASE / "model.safetensors"
    if initial_weights is not None:
        weights_path, parent_sha256 = initial_weights
        if file_sha256(weights_path) != parent_sha256:
            raise ValueError("Unexpected starting weights")
        chat.model.load_weights(str(weights_path), strict=True)
        chat.mx.eval(chat.model.parameters())
    schedule, development, counts = prepare_data(chat.tokenizer)
    if kind_loss_weights is not None:
        allowed = set(counts) - ({"choice"} if retention_weight else set())
        if set(kind_loss_weights) - allowed or any(not math.isfinite(w) or w <= 0 for w in kind_loss_weights.values()):
            raise ValueError("Loss weights must be positive and refer to supervised example types")
    if callable(checkpoints):
        checkpoints = checkpoints(len(schedule))
    reference_name = "release" if initial_weights is None else "starting checkpoint"
    plan = dict(
        parent_sha256=parent_sha256, seed=seed, input_sha256=file_sha256(CURRICULUM),
        training_sha256=file_sha256(output/"curriculum.json"),
        development_sha256=file_sha256(output/"development.json"),
        source_counts=counts, rank=rank, alpha=rank, attention_layers=DEPTH,
        peak_lr=peak_lr, final_lr=final_lr, updates=len(schedule), retention_weight=retention_weight,
        checkpoint_steps=sorted(checkpoints),
        selection=f"Highest number of correct development responses among candidates with at most "
                  f"{stop_tolerance} fewer natural stops than the {reference_name}; tie-break by target NLL "
                  "and then earlier checkpoint.",
        objective=(f"Final assistant turn cross-entropy plus forward KL to the {reference_name} on training continuations."
                   if retention_weight else "Mean final assistant turn or gold continuation cross-entropy."),
        adapter_implementation_sha256=file_sha256(ADAPTER_IMPL),
    )
    if kind_loss_weights:
        plan["kind_loss_weights"] = kind_loss_weights
    if initial_weights is not None:
        plan["release_reference_sha256"] = WEIGHT_SHA256
    atomic_json(output / "plan.json", plan)
    print("Mixed SFT data:", dict(counts), flush=True)

    def encode(row):
        if row["kind"] != "choice":
            return completion(chat.tokenizer, row["messages"])
        tokens, boundary, removed = pair_tokens(chat.tokenizer, row["context"], row["answer"], MAX_SEQUENCE)
        if removed:
            raise ValueError("A training choice would be truncated")
        return tokens[:-1], [-100] * (boundary - 1) + tokens[boundary:]

    def pack(rows):
        encoded = [encode(row) for row in rows]
        width = ((max(len(x) for x, _ in encoded) + 15) // 16) * 16
        if width > MAX_SEQUENCE:
            raise ValueError("A training input exceeds the data plan")
        inputs = np.zeros((len(rows), width), dtype=np.int32)
        targets = np.full_like(inputs, -100)
        for index, (sequence, answer) in enumerate(encoded):
            inputs[index, :len(sequence)] = sequence
            targets[index, :len(answer)] = answer
        return mx.array(inputs), mx.array(targets)

    def training_batch(rows):
        supervised = [row for row in rows if row["kind"] != "choice"] if retention_weight else rows
        anchors = pack([row for row in rows if row["kind"] == "choice"]) if retention_weight else None
        weights = (mx.array([kind_loss_weights.get(row["kind"], 1.) for row in supervised], dtype=mx.float32)
                   if kind_loss_weights else None)
        return pack(supervised), anchors, weights

    train = [training_batch(rows) for rows in schedule]
    dev_batches = [pack(development[i:i+4]) for i in range(0, len(development), 4)]
    base = mx.load(str(weights_path))
    config = TransformerConfig(**chat.config["model"])
    reference = chat.model
    reference.freeze()
    policy = TransformerLM(config)
    policy.load_weights(list(base.items()), strict=True)
    policy.eval()
    policy.freeze()
    spec = importlib.util.spec_from_file_location("solstice_frozen_lora_adapter", ADAPTER_IMPL)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    mx.random.seed(seed)
    layers = {}
    for index in range(len(policy.blocks)-DEPTH, len(policy.blocks)):
        attn = policy.blocks[index].attn
        for target in ("qkv_proj", "proj"):
            layer = adapter.LoRALinear(getattr(attn, target), rank, rank)
            setattr(attn, target, layer)
            layers[f"blocks.{index}.attn.{target}"] = layer
    trainable = dict(tree_flatten(policy.trainable_parameters()))
    if trainable.keys() != {name + suffix for name in layers for suffix in (".lora_a", ".lora_b")}:
        raise ValueError("Unexpected trainable parameters")
    mx.set_cache_limit(1024**3)
    mx.eval(trainable, base)

    def response_loss(model, inputs, targets, weights=None):
        losses = model(inputs, targets=targets)["token_loss"]
        mask = targets != -100
        per_reply = (losses * mask).sum(axis=1) / mask.sum(axis=1)
        return per_reply.mean() if weights is None else (per_reply * weights).sum() / weights.sum()

    def score_development(model, step):
        chat.model = model
        natural_stops = good = 0
        by_family = Counter()
        try:
            for row in development:
                reply = chat.generate(row["messages"][:-1], MAX_TOKENS)
                natural = reply["stop_reason"] in ("document_end", "turn_end")
                if grade_response is None:
                    checks = row.get("checks")
                    correct = (check(reply["text"], checks) if checks
                               else canonical(reply["text"]) == canonical(row["expected"]))
                else:
                    correct = grade_response(row, reply)
                passed = natural and correct
                natural_stops += natural
                good += passed
                by_family[row["family"]] += passed
            nll = sum(response_loss(model, x, y).item() for x, y in dev_batches)/len(dev_batches)
        finally:
            chat.model = reference
        print(f"Development {step}: {good}/{len(development)} correct, "
              f"{natural_stops}/{len(development)} natural stops, target NLL {nll:.4f}", flush=True)
        return dict(step=step, correct=good, natural_stops=natural_stops, target_nll=nll, by_family=by_family)

    def merge():
        weights = dict(base)
        for name, layer in layers.items():
            weights[name+".weight"] = base[name+".weight"] + (layer.lora_a @ layer.lora_b).T * layer.scale
        mx.eval(weights)
        dense = TransformerLM(config)
        dense.load_weights(list(weights.items()), strict=True)
        dense.eval()
        return dense, weights

    def training_loss(inputs, targets, weights, anchors, positions, teacher):
        loss = response_loss(policy, inputs, targets, weights)
        if anchors is None:
            return loss
        scores = policy(anchors)["logits"][positions]
        student = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
        return loss + retention_weight * (mx.exp(teacher) * (teacher-student)).sum(axis=-1).mean()

    optimizer = optim.AdamW(learning_rate=peak_lr, weight_decay=0.)
    optimizer.init(policy.trainable_parameters())
    grad = nn.value_and_grad(policy, training_loss)
    all_dev = [score_development(reference, 0)]
    history = []
    chosen = None
    for step, ((inputs, targets), anchor_batch, weights) in enumerate(train, 1):
        anchors = positions = teacher = None
        if anchor_batch is not None:
            anchors, anchor_targets = anchor_batch
            positions = tuple(mx.array(axis) for axis in np.nonzero(np.array(anchor_targets) != -100))
            scores = reference(anchors)["logits"][positions]
            teacher = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
            mx.eval(teacher)
        loss, raw = grad(inputs, targets, weights, anchors, positions, teacher)
        update, norm = optim.clip_grad_norm(raw, 1.)
        mx.eval(loss, norm)
        record = dict(step=step, loss=loss.item(), grad_norm=norm.item())
        if not all(map(math.isfinite, (record["loss"], record["grad_norm"]))):
            raise ValueError("Nonfinite SFT update")
        optimizer.learning_rate = learning_rate(step, len(train), peak_lr, final_lr, .08)
        optimizer.update(policy, update)
        mx.eval(policy.trainable_parameters(), optimizer.state)
        history.append(record)
        if step % 8 == 0:
            print(f"Update {step}/{len(train)} loss {record['loss']:.4f}", flush=True)
        if step not in checkpoints:
            continue
        dense, weights = merge()
        result = score_development(dense, step)
        all_dev.append(result)
        atomic_json(output/"development-results.json", all_dev)
        atomic_json(output/"training.json", history)
        if result["natural_stops"] < all_dev[0]["natural_stops"] - stop_tolerance:
            continue
        def key(metrics):
            return metrics["correct"], -metrics["target_nll"], -metrics["step"]
        if chosen is None or key(result) > key(chosen[0]):
            chosen = (result, weights)

    if chosen is None:
        raise ValueError("No evaluated checkpoint met the natural-stop requirement")
    result, weights = chosen
    checkpoint = output / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    temporary, destination = (checkpoint/name for name in ("model.pending.safetensors", "model.safetensors"))
    mx.save_safetensors(str(temporary), weights)
    digest = file_sha256(temporary)
    if digest == parent_sha256:
        raise ValueError("No weight change")
    temporary.replace(destination)
    manifest = dict(parent_sha256=parent_sha256, sha256=digest, updates=result["step"],
                    completed_updates=len(history), method=plan["objective"])
    if initial_weights is not None:
        manifest["release_reference_sha256"] = WEIGHT_SHA256
    atomic_json(checkpoint/"manifest.json", manifest)
    print(f"Selected exported checkpoint at update {result['step']}.", flush=True)


def main():
    with lock(OUTPUT/".sft.lock"):
        if not (OUTPUT/"checkpoint/manifest.json").exists():
            fit()
        evaluate(OUTPUT, label="sft")


if __name__ == "__main__":
    main()
