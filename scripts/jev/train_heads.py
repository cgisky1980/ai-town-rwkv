# -*- coding: utf-8 -*-
"""Train the town JEV decision heads (RWKV-0.1B mean-hidden + linear heads).

Input: dataset JSONL produced by `cargo run --release -p host --example jev_dataset -- <out> <trace...>`
  rows: {"task": "intent"|"choice"|"chat_op", "prompt": "...", "label": "..."}
Features: ai00-engine features --model <rwkv-0.1b.gguf> --data prompts.jsonl --out hidden.jsonl
Output: <out>/life-intent-head.json, action-choice-head.json, chat-op-head.json, manifest.json

Usage:
  uv run --with torch scripts/jev/train_heads.py \
    --dataset %TEMP%/jev-work/dataset.jsonl \
    --engine target/builtin-model/ai00-engine.exe \
    --model %LOCALAPPDATA%/ai00_engine/models/shoumenchougou/rwkv7-g1d-0.1b-Q4_K_M.gguf \
    --out config/jev/heads
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import torch

LIFE_INTENTS = ["eat", "rest", "work", "read", "social", "explore", "home", "wait", "mode"]
CHAT_OP_LABELS = ["say", "leave"]
CHOICE_LABELS = ["no", "yes"]


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def extract_features(engine: str, model: str, prompts: list[str], cache: Path | None) -> torch.Tensor:
    digest = hashlib.sha256("\n\x1e".join(prompts).encode("utf-8")).hexdigest()
    if cache is not None and cache.is_file():
        saved = torch.load(cache, weights_only=True)
        if saved.get("digest") == digest:
            return saved["features"]
    with tempfile.TemporaryDirectory(prefix="jev-features-") as tmp:
        data = Path(tmp) / "data.jsonl"
        out = Path(tmp) / "out.jsonl"
        with data.open("w", encoding="utf-8") as f:
            for prompt in prompts:
                f.write(json.dumps({"text": prompt}, ensure_ascii=False) + "\n")
        subprocess.run(
            [engine, "features", "--model", model, "--data", str(data), "--out", str(out)],
            check=True,
        )
        rows = load_rows(out)
        rows.sort(key=lambda r: r["idx"])
        assert [r["idx"] for r in rows] == list(range(len(prompts))), "feature idx mismatch"
        features = torch.tensor([r["hidden"] for r in rows], dtype=torch.float32)
    if cache is not None:
        torch.save({"digest": digest, "features": features}, cache)
    return features


def fit(
    features: torch.Tensor,
    labels: torch.Tensor,
    classes: list[str],
    seed: int = 42,
    class_weighted: bool = True,
) -> dict:
    """Same recipe as CUA-RSI train_route_heads.py fit(): normalize, class weights, LBFGS, L2 0.01."""
    torch.manual_seed(seed)
    mean = features.mean(0)
    scale = features.std(0, correction=0).clamp_min(1e-5)
    normalized = (features - mean) / scale
    head = torch.nn.Linear(features.shape[1], len(classes))
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=150, line_search_fn="strong_wolfe")
    counts = torch.bincount(labels, minlength=len(classes)).float()
    class_weight = (
        len(labels) / (len(classes) * counts.clamp_min(1))
        if class_weighted
        else torch.ones(len(classes))
    )

    def closure():
        optimizer.zero_grad()
        errors = torch.nn.functional.cross_entropy(head(normalized), labels, reduction="none")
        loss = (errors * class_weight[labels]).mean() + 0.01 * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        weight = (head.weight / scale).contiguous()
        bias = (head.bias - weight @ mean).contiguous()
    return {
        "kind": "linear",
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weight": weight.tolist(),
        "bias": bias.tolist(),
        "labels": classes,
    }


def logits_of(head: dict, features: torch.Tensor) -> torch.Tensor:
    weight = torch.tensor(head["weight"], dtype=torch.float32)
    bias = torch.tensor(head["bias"], dtype=torch.float32)
    return features @ weight.T + bias


def report(pred: torch.Tensor, labels: torch.Tensor, classes: list[str]) -> dict:
    total = len(labels)
    correct = int((pred == labels).sum())
    per_class = {}
    for i, name in enumerate(classes):
        mask = labels == i
        per_class[name] = f"{int((pred[mask] == i).sum())}/{int(mask.sum())}"
    confusions = Counter()
    for t, p in zip(labels.tolist(), pred.tolist()):
        if t != p:
            confusions[f"{classes[t]}->{classes[p]}"] += 1
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "per_class": per_class,
        "confusions": dict(confusions.most_common(8)),
    }


def group_key(prompt: str) -> str:
    """候选样本的状态文本（去掉前后两处候选），同一状态的所有候选归为一组。"""
    body = prompt.split("\nUser: ", 1)[-1]
    if "\n候选：" not in body:
        return body
    body = body.rsplit("\n候选：", 1)[0]
    if body.startswith("候选："):
        body = body.split("\n", 1)[1] if "\n" in body else body
    return body


def cross_validate(
    features: torch.Tensor,
    labels: list[str],
    classes: list[str],
    groups: list[str],
    folds: int,
    seed: int = 42,
    class_weighted: bool = True,
) -> dict:
    """Group k-fold CV; reports per-row accuracy and, for choice rows, per-state top-1 accuracy."""
    unique = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(unique)
    fold_of = {g: i % folds for i, g in enumerate(unique)}
    y = torch.tensor([classes.index(label) for label in labels])
    pred = torch.full_like(y, -1)
    yes_prob = torch.zeros(len(labels))
    for fold in range(folds):
        test = [i for i, g in enumerate(groups) if fold_of[g] == fold]
        train = [i for i, g in enumerate(groups) if fold_of[g] != fold]
        if not test or not train:
            continue
        head = fit(features[train], y[train], classes, seed, class_weighted)
        logits = logits_of(head, features[test])
        pred[test] = logits.argmax(1)
        if "yes" in classes:
            yes_prob[test] = logits[:, classes.index("yes")]
    result = report(pred, y, classes)
    if "yes" in classes:
        # 每个状态（组）里选 yes 概率最高的候选，看是不是老师选的那个。
        states: dict[str, list[int]] = {}
        for i, g in enumerate(groups):
            states.setdefault(g, []).append(i)
        hits = 0
        for indexes in states.values():
            best = max(indexes, key=lambda i: float(yes_prob[i]))
            if labels[best] == "yes":
                hits += 1
        result["state_top1"] = f"{hits}/{len(states)}"
        result["state_accuracy"] = round(hits / len(states), 4) if states else 0.0
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = load_rows(args.dataset)
    by_task: dict[str, list[dict]] = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
    all_prompts = [row["prompt"] for row in rows]
    cache = args.dataset.with_suffix(args.dataset.suffix + ".features.pt")
    features = extract_features(args.engine, args.model, all_prompts, cache)
    metrics = {}

    def train_task(
        task: str, classes: list[str], grouped: bool, class_weighted: bool
    ) -> dict | None:
        task_rows = by_task.get(task, [])
        if not task_rows:
            return None
        # 样本按请求交错写入（意图、候选、交谈混在一起），按任务取对应行，不能按块切片。
        task_features = torch.stack(
            [features[i] for i, row in enumerate(rows) if row["task"] == task]
        )
        labels = [row["label"] for row in task_rows]
        groups = (
            [group_key(row["prompt"]) for row in task_rows]
            if grouped
            else [f"{task}:{i}" for i in range(len(task_rows))]
        )
        cv = cross_validate(
            task_features,
            labels,
            classes,
            groups,
            args.folds,
            class_weighted=class_weighted,
        )
        y = torch.tensor([classes.index(label) for label in labels])
        head = fit(task_features, y, classes, class_weighted=class_weighted)
        metrics[task] = {
            "counts": dict(Counter(labels)),
            "class_weighted": class_weighted,
            "cv": cv,
        }
        return head

    intent = train_task("intent", LIFE_INTENTS, grouped=False, class_weighted=False)
    choice = train_task("choice", CHOICE_LABELS, grouped=True, class_weighted=True)
    chat_op = train_task("chat_op", CHAT_OP_LABELS, grouped=False, class_weighted=True)
    args.out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, head in (
        ("life-intent-head.json", intent),
        ("action-choice-head.json", choice),
        ("chat-op-head.json", chat_op),
    ):
        if head is None:
            continue
        dest = args.out / name
        dest.write_text(json.dumps(head, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        files[name] = {"bytes": dest.stat().st_size, "labels": head["labels"]}
    manifest = {
        "format": 1,
        "model": Path(args.model).name,
        "samples": len(rows),
        "files": files,
        "metrics": metrics,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
