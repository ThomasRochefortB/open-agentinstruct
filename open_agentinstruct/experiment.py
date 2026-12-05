"""Prepare held-out splits, fine-tune a causal LM, and compare fixed-budget runs."""

import argparse
import json
import math
import random
import re
from collections import Counter
from hashlib import sha256
from itertools import cycle
from pathlib import Path


def read_rows(path):
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                messages = row.get("messages")
                if messages is None:
                    messages = [
                        {"role": "user", "content": row["instruction"]},
                        {"role": "assistant", "content": row["answer"]},
                    ]
                if (
                    not isinstance(messages, list)
                    or len(messages) < 2
                    or any(
                        not isinstance(message, dict)
                        or message.get("role")
                        not in {"system", "user", "assistant", "tool"}
                        or not isinstance(message.get("content"), str)
                        for message in messages
                    )
                ):
                    raise ValueError("expected messages with roles and text")
                if not any(message["role"] == "user" for message in messages) or (
                    messages[-1]["role"] != "assistant"
                    or not messages[-1]["content"].strip()
                ):
                    raise ValueError(
                        "expected a user message and a final assistant answer"
                    )
                metadata = row.get("metadata", {})
                if not isinstance(metadata, dict):
                    raise ValueError("expected metadata to be an object")
                rows.append({"messages": messages, "metadata": metadata})
            except (AttributeError, TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not rows:
        raise ValueError(f"No examples in {path}")
    return rows


def prompt_fingerprint(row):
    prompts = [
        " ".join(message["content"].casefold().split())
        for message in row["messages"]
        if message["role"] == "user"
    ]
    return sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest()


def group_id(row, group_by):
    metadata = row["metadata"]
    if group_by:
        group = metadata.get(group_by)
        if not isinstance(group, str) or not group:
            raise ValueError(
                f"All rows need metadata.{group_by} to group on that field."
            )
        return group
    source = metadata.get("source", "")
    if isinstance(source, str) and source.lower().endswith(".pdf"):
        return source
    return metadata.get("seed_id") or prompt_fingerprint(row)


def split_rows(rows, fraction, seed, group_by=None):
    groups = sorted({group_id(row, group_by) for row in rows})
    if not 0 < fraction < 1 or len(groups) < 2:
        raise ValueError(
            "A split requires at least two groups and a fraction between zero and one."
        )
    random.Random(seed).shuffle(groups)
    test_groups = set(
        groups[: max(1, min(len(groups) - 1, round(len(groups) * fraction)))]
    )
    train, test = [], []
    for row in rows:
        (test if group_id(row, group_by) in test_groups else train).append(row)
    ensure_disjoint(train, test, group_by)
    return train, test


def ensure_disjoint(train, test, group_by):
    train_groups = {group_id(row, group_by) for row in train}
    test_groups = {group_id(row, group_by) for row in test}
    train_prompts = {prompt_fingerprint(row) for row in train}
    test_prompts = {prompt_fingerprint(row) for row in test}
    if train_groups & test_groups or train_prompts & test_prompts:
        raise ValueError(
            "Training and held-out data share a seed group or a user prompt."
        )


def serialize_message(message):
    content = message["content"]
    if message.get("tool_calls"):
        content = json.dumps(message["tool_calls"], ensure_ascii=False)
    if message["role"] == "tool" and message.get("tool_call_id"):
        content = f'{message["tool_call_id"]}: {content}'
    return content


def tokenize_conversation(messages, tokenizer):
    input_ids, labels = [], []
    if tokenizer.bos_token_id is not None:
        input_ids.append(tokenizer.bos_token_id)
        labels.append(-100)
    for message in messages:
        role_tokens = tokenizer.encode(
            message["role"].title() + ":\n", add_special_tokens=False
        )
        content_tokens = tokenizer.encode(
            serialize_message(message) + "\n", add_special_tokens=False
        )
        if message["role"] == "assistant" and tokenizer.eos_token_id is not None:
            content_tokens.append(tokenizer.eos_token_id)
        input_ids.extend(role_tokens + content_tokens)
        labels.extend([-100] * len(role_tokens))
        labels.extend(
            content_tokens
            if message["role"] == "assistant"
            else [-100] * len(content_tokens)
        )
    return input_ids, labels


def answer_scores(prediction, reference):
    predicted = re.findall(r"\w+", prediction.casefold())
    expected = re.findall(r"\w+", reference.casefold())
    if not predicted or not expected:
        exact = float(prediction.strip().casefold() == reference.strip().casefold())
        return exact, exact
    common = sum((Counter(predicted) & Counter(expected)).values())
    return float(predicted == expected), 2 * common / (len(predicted) + len(expected))


def score_model(model, tokenizer, rows, args, torch):
    model.eval()
    exact = f1 = 0.0
    with torch.inference_mode():
        for row in rows:
            messages = row["messages"]
            prefix, _ = tokenize_conversation(messages[:-1], tokenizer)
            prefix.extend(tokenizer.encode("Assistant:\n", add_special_tokens=False))
            ids = torch.tensor(
                [prefix[-(args.max_length - args.max_new_tokens) :]], device=args.device
            )
            result = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
            prediction = tokenizer.decode(
                result[0, ids.shape[1] :], skip_special_tokens=True
            )
            answer = prediction.partition("\nUser:")[0].strip()
            match, overlap = answer_scores(answer, messages[-1]["content"])
            exact += match
            f1 += overlap
    return {
        "examples": len(rows),
        "exact_match": exact / len(rows),
        "token_f1": f1 / len(rows),
    }


def train_model(model, tokenizer, rows, args, torch):
    examples = []
    for row in rows:
        ids, labels = tokenize_conversation(row["messages"], tokenizer)
        if len(ids) <= args.max_length and any(label != -100 for label in labels[1:]):
            examples.append((ids, labels))
    if not examples:
        raise ValueError(
            "All training examples exceed --max-length or lack assistant tokens."
        )
    random.Random(args.seed).shuffle(examples)
    sampler = cycle(examples)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    tokens = 0
    model.train()
    for _ in range(args.steps):
        ids, labels = next(sampler)
        tokens += len(ids)
        optimizer.zero_grad(set_to_none=True)
        inputs = torch.tensor([ids], device=args.device)
        targets = torch.tensor([labels], device=args.device)
        loss = model(input_ids=inputs, labels=targets).loss
        if not math.isfinite(loss.item()):
            raise ValueError("Training produced non-finite loss.")
        loss.backward()
        optimizer.step()
    return {
        "usable_examples": len(examples),
        "skipped_examples": len(rows) - len(examples),
        "optimizer_steps": args.steps,
        "tokens_seen": tokens,
    }


def run(args):
    if (
        args.steps < 1
        or not 0 < args.max_new_tokens < args.max_length
        or not (math.isfinite(args.learning_rate) and args.learning_rate > 0)
    ):
        raise ValueError(
            "Use positive steps, learning rate, and a generation limit below --max-length."
        )
    train = read_rows(args.train)
    test = read_rows(args.test)
    arms = {"candidate": train}
    if args.baseline:
        arms["control"] = read_rows(args.baseline)
    for rows in arms.values():
        ensure_disjoint(rows, test, args.group_by)

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ValueError(
            "Install PyTorch and Transformers in the experiment environment."
        ) from exc

    load_options = {"revision": args.revision, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **load_options)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must provide an end-of-sequence token.")

    def load_model():
        torch.manual_seed(args.seed)
        return AutoModelForCausalLM.from_pretrained(
            args.model, **load_options, use_safetensors=True
        ).to(args.device)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    model = load_model()
    report = {
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "base": score_model(model, tokenizer, test, args, torch),
    }
    for name, rows in arms.items():
        if name == "control":
            del model
            model = load_model()
        training = train_model(model, tokenizer, rows, args, torch)
        report[name] = {
            "training": training,
            "held_out": score_model(model, tokenizer, test, args, torch),
        }
        model.save_pretrained(args.output_dir / name)
        tokenizer.save_pretrained(args.output_dir / name)
    if args.baseline:
        report["candidate_minus_control"] = {
            metric: report["candidate"]["held_out"][metric]
            - report["control"]["held_out"][metric]
            for metric in ("exact_match", "token_f1")
        }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser(
        "split", help="Create disjoint train and held-out JSONL files"
    )
    split.add_argument("input", type=Path)
    split.add_argument("output_dir", type=Path)
    split.add_argument("--test-fraction", type=float, default=0.2)
    experiment = commands.add_parser(
        "run", help="Fine-tune and score a candidate and optional control"
    )
    experiment.add_argument("--model", required=True)
    experiment.add_argument(
        "--revision", help="Model commit or tag for reproducible runs"
    )
    experiment.add_argument("--train", type=Path, required=True)
    experiment.add_argument("--test", type=Path, required=True)
    experiment.add_argument(
        "--baseline", type=Path, help="Optional control training data"
    )
    experiment.add_argument("--output-dir", type=Path, required=True)
    experiment.add_argument("--device", default="cpu")
    experiment.add_argument("--steps", type=int, default=100)
    experiment.add_argument("--learning-rate", type=float, default=2e-5)
    experiment.add_argument("--max-length", type=int, default=512)
    experiment.add_argument("--max-new-tokens", type=int, default=64)
    for command in (split, experiment):
        command.add_argument("--seed", type=int, default=42)
        command.add_argument(
            "--group-by", help="Metadata field identifying an original document"
        )
    args = parser.parse_args()
    try:
        if args.command == "split":
            partitions = split_rows(
                read_rows(args.input), args.test_fraction, args.seed, args.group_by
            )
            args.output_dir.mkdir(parents=True, exist_ok=False)
            for name, rows in zip(("train", "test"), partitions):
                with (args.output_dir / f"{name}.jsonl").open(
                    "w", encoding="utf-8"
                ) as output:
                    for row in rows:
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{name}: {len(rows)} examples")
        else:
            run(args)
            print(args.output_dir / "metrics.json")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
