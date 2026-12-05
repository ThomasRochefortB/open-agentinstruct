"""Run one seed through a workflow and record generation quality and cost."""

import json
import random
from collections import Counter
from dataclasses import asdict
from hashlib import sha256

from ..utils.text_extraction import parse_instruction_answer_pairs
from .content_transformation import content_transformation_flow
from .instruction_generation import generate_instructions
from .instruction_refinement import refine_instructions
from .quality import verify_pair
from .tool_traces import generate_trace


class RequestBudget:
    def __init__(self, complete, limit, collect_usage):
        self.complete = complete
        self.limit = limit
        self.collect_usage = collect_usage
        self.requests = 0
        self.skipped = 0
        self.usage = Counter()

    def record_usage(self, usage):
        for field in ("prompt_tokens", "completion_tokens", "cost"):
            value = usage.get(field)
            if type(value) in (int, float) and value >= 0:
                self.usage[field] += value

    async def __call__(self, system_prompt, user_prompt, *, model=None):
        if self.limit is not None and self.requests >= self.limit:
            self.skipped += 1
            return None
        self.requests += 1
        options = {"model": model} if model else {}
        if self.collect_usage:
            options["on_usage"] = self.record_usage
        return await self.complete(system_prompt, user_prompt, **options)


def sample_messages(pair):
    return pair.get("messages") or [
        {"role": "user", "content": pair["instruction"]},
        {"role": "assistant", "content": pair["answer"]},
    ]


async def process_seed(
    text,
    task,
    content_agents,
    instruction_agents,
    one_shot_example,
    workflow,
    args,
    complete,
):
    seed_id = sha256(text.encode()).hexdigest()
    rng = (
        random.Random(f"{args.seed}:{task}:{seed_id}")
        if args.seed is not None
        else random
    )
    budget = RequestBudget(complete, args.request_budget, bool(args.audit_dir))

    async def review(system, user):
        return await budget(system, user, model=args.review_model)

    if args.single_prompt:
        transformed = []
        output = await budget(
            "Write a self-contained instruction and correct answer from the provided seed. "
            "Use Instruction: and Answer: labels. For reading comprehension, include the source "
            "passage and the question with Passage: and Question: headings. For multiple choice, "
            "label the options with letters and provide exactly one correct option.",
            json.dumps({"task": task, "seed": text}, ensure_ascii=False),
        )
        pairs = parse_instruction_answer_pairs(output) if output else []
        for pair in pairs:
            pair["original_text"] = text
    else:
        transformed = await content_transformation_flow(
            text, content_agents, budget, args.debug, rng=rng
        )
        pairs = await generate_instructions(
            transformed,
            instruction_agents,
            one_shot_example,
            budget,
            text,
            args.debug,
            routes=workflow.get("routes"),
            rng=rng,
        )
    audit = Counter(
        {"transformed_passages": len(transformed), "seed_pairs": len(pairs)}
    )
    tool_task = task in {"tool_use", "web_agent"}
    accepted = []
    seen = set()
    traces_attempted = 0

    async def review_candidates(candidates):
        nonlocal traces_attempted
        audit["candidates"] += len(candidates)
        if tool_task:
            # Keep the total number of instrumented conversations per seed bounded.
            slots = 3 - traces_attempted
            candidates = rng.sample(candidates, min(slots, len(candidates)))
            traces_attempted += len(candidates)
        eligible = []
        for original in candidates:
            pair = (
                await generate_trace(original, task, budget) if tool_task else original
            )
            if pair is None:
                audit["rejected_tool_trace"] += 1
                continue
            messages = sample_messages(pair)
            encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False)
            sample_id = sha256(encoded.encode()).hexdigest()
            if sample_id in seen:
                audit["duplicates"] += 1
                continue
            seen.add(sample_id)
            verdict = await verify_pair(
                pair, task, review, independent_review=tool_task or args.review_all
            )
            audit[verdict.status] += 1
            audit[f"reason_{verdict.reason}"] += 1
            audit.update(f"flag_{flag}" for flag in verdict.review_flags)
            if verdict.status == "rejected":
                continue
            eligible.append(original)
            accepted.append(
                {
                    **pair,
                    "messages": messages,
                    "sample_id": sample_id,
                    "seed_id": seed_id,
                    "verification": asdict(verdict),
                }
            )
        return eligible

    # Verify originals first so a limited request budget can still produce usable data.
    originals = await review_candidates(pairs[:1] if tool_task else pairs)
    if (
        originals
        and not args.skip_refinement
        and not args.single_prompt
        and args.refinement_rounds
    ):
        refinements = await refine_instructions(
            originals,
            budget,
            max_rounds=args.refinement_rounds,
            variant_goals=workflow.get("refinements"),
            keep_originals=True,
        )
        await review_candidates(refinements[len(originals) :])
    if tool_task and traces_attempted < 3:
        await review_candidates(pairs[1:])
    return accepted, {
        "seed_id": seed_id,
        "counts": dict(audit),
        "requests": budget.requests,
        "requests_skipped": budget.skipped,
        "reported_usage": dict(budget.usage),
    }
