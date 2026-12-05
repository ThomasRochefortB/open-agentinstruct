import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from open_agentinstruct.agents.pipeline import RequestBudget
from open_agentinstruct.agents.quality import verify_pair
from open_agentinstruct.agents.tool_traces import execute_tool, generate_trace
from open_agentinstruct.cli import (
    get_default_agent_config_path,
    main_async,
    setup_parser,
)
from open_agentinstruct.utils.agent_utils import load_agent_configs
from open_agentinstruct.workflows import (
    design_workflow,
    load_workflow,
    validate_workflow,
)


RC = "Passage: The meeting started at noon.\nQuestion: When did the meeting start?"


def test_bundled_workflows_validate_and_cover_the_reading_taxonomy():
    root = Path(get_default_agent_config_path())
    for path in (root / "instruction_generation").glob("*_instruction.json"):
        name = path.name.removesuffix("_instruction.json")
        content, instructions, _ = load_agent_configs(root, name)
        validate_workflow(load_workflow(root, name), content, instructions)
        if name == "reading_comprehension":
            assert len(instructions) == 43


def test_verification_requires_evidence_from_the_passage_and_checks_unanswerability():
    pair = {"instruction": RC, "answer": "Noon."}
    good = AsyncMock(
        return_value=json.dumps(
            {"status": "answerable", "correct": True, "evidence": ["started at noon"]}
        )
    )
    bad = AsyncMock(
        return_value=json.dumps(
            {
                "status": "answerable",
                "correct": True,
                "evidence": ["When did the meeting start?"],
            }
        )
    )
    assert (
        asyncio.run(verify_pair(pair, "reading_comprehension", good)).status
        == "verified"
    )
    assert (
        asyncio.run(verify_pair(pair, "reading_comprehension", bad)).reason
        == "evidence_is_not_in_example"
    )
    variant = {
        "instruction": "Passage: The meeting took place.\nQuestion: When did the meeting start?",
        "answer": "No start time is given.",
        "refinement_kind": "unanswerable",
        "prior_instruction": RC,
    }
    good.return_value = '{"status":"unanswerable","correct":true}'
    assert (
        asyncio.run(verify_pair(variant, "reading_comprehension", good)).reason
        == "unanswerable"
    )
    variant["instruction"] = "Passage: The meeting took place.\nQuestion: Who attended?"
    assert asyncio.run(verify_pair(variant, "reading_comprehension", good)).reason == (
        "counterfactual_must_edit_passage_and_keep_question"
    )


def test_multiple_choice_requires_one_independently_correct_option():
    candidate = {"instruction": "Which is even?\nA) 2\nB) 4", "answer": "A"}
    judge = AsyncMock(
        return_value='{"status":"answerable","correct":true,"correct_options":["A","B"]}'
    )
    assert asyncio.run(
        verify_pair(candidate, "multiple_choice_question", judge)
    ).reason == ("multiple_choice_requires_one_correct_option")


def test_workflow_design_validates_references_and_ignores_unrecognized_fields():
    agent = {
        "name": "Agent",
        "system_prompt": "Teach the skill",
        "user_prompt_template": "Use {text}",
    }
    design = {
        "content_agents": [agent],
        "instruction_agents": [agent],
        "routes": {"Agent": ["Agent"]},
        "refinements": {"harder": "Raise the difficulty"},
        "executable": "never used",
    }
    complete = AsyncMock(return_value=json.dumps(design))
    assert "executable" not in asyncio.run(design_workflow("Teach fractions", complete))
    design["routes"]["Agent"] = ["Missing"]
    complete.return_value = json.dumps(design)
    with pytest.raises(ValueError, match="Routes"):
        asyncio.run(design_workflow("Teach fractions", complete))


def test_tool_trace_contains_actual_results_and_has_no_generic_execution():
    pair = {
        "instruction": "Compute a sum",
        "answer": "unused",
        "original_text": "A seed.",
    }
    plan = {
        "turns": [
            {"user": "Can you add two numbers?", "calls": []},
            {
                "user": "Add 2 and 3",
                "calls": [
                    {
                        "name": "calculate",
                        "arguments": {"operation": "add", "left": 2, "right": 3},
                    }
                ],
            },
        ]
    }
    complete = AsyncMock(side_effect=[json.dumps(plan), "Which numbers?", "5"])
    trace = asyncio.run(generate_trace(pair, "tool_use", complete))["messages"]
    assert [message["role"] for message in trace] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert trace[4]["tool_calls"][0]["id"] == trace[5]["tool_call_id"]
    assert json.loads(trace[5]["content"]) == {"value": 5}
    assert execute_tool("arbitrary", {"input": "text"}, []) == {
        "error": "unknown_tool_or_invalid_arguments"
    }


def test_request_budget_counts_logical_requests_and_only_reported_usage():
    async def run():
        async def complete(system, user, *, on_usage):
            on_usage({"cost": 0.02, "prompt_tokens": 5})
            return "ok"

        budget = RequestBudget(complete, 1, True)
        assert await budget("system", "user") == "ok"
        assert await budget("system", "user") is None
        assert (budget.requests, budget.skipped, budget.usage["cost"]) == (1, 1, 0.02)

    asyncio.run(run())


def test_cli_reads_generated_workflow_and_writes_verified_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config_dir = tmp_path / "configs" / "workflows"
    config_dir.mkdir(parents=True)
    content = {
        "name": "Passage",
        "system_prompt": "transform",
        "user_prompt_template": "{text}",
    }
    unselected = {
        "name": "Other",
        "system_prompt": "other",
        "user_prompt_template": "{text}",
    }
    selected = {
        "name": "Question",
        "system_prompt": "question",
        "user_prompt_template": "{text}",
    }
    (config_dir / "reading_comprehension.json").write_text(
        json.dumps(
            {
                "content_agents": [content],
                "instruction_agents": [unselected, selected],
                "routes": {"Passage": ["Question"]},
            }
        )
    )
    dataset, output, audit = (
        tmp_path / name for name in ("paper.pdf", "output", "audit")
    )
    args = setup_parser().parse_args(
        [
            "--dataset-names",
            "mock/seeds",
            "--all-tasks",
            "--debug",
            "--request-budget",
            "3",
            "--agent-config-path",
            str(config_dir.parent),
            "--output-dir",
            str(output),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--audit-dir",
            str(audit),
        ]
    )

    async def complete(system, user, *, model, session, on_usage):
        on_usage({"prompt_tokens": 1})
        if system == "transform":
            return "The meeting started at noon."
        if system == "question":
            return f"Instruction: {RC}\nAnswer: Noon."
        if system.startswith("Independently review"):
            return (
                '{"status":"answerable","correct":true,"evidence":["started at noon"]}'
            )
        pytest.fail(f"Unexpected generator: {system}")

    with patch(
        "open_agentinstruct.cli.get_text_chunks", return_value=[(dataset.name, "seed")]
    ), patch("open_agentinstruct.cli.async_chat_completion", side_effect=complete):
        asyncio.run(main_async(args))
    row = json.loads((output / "reading_comprehension.jsonl").read_text())
    event = json.loads((audit / "reading_comprehension.audit.jsonl").read_text())
    assert row["messages"][-1]["content"] == "Noon."
    assert row["metadata"]["verification"]["status"] == "verified"
    assert event["reported_usage"] == {"prompt_tokens": 3}
    assert event["requests_skipped"] == 3
