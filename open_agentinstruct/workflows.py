"""Load and generate declarative, text-only agent workflows."""

import argparse
import asyncio
import json
import re
from pathlib import Path
from string import Formatter

from dotenv import load_dotenv

from .agents.async_chat import DEFAULT_MODEL, async_chat_completion, openrouter_model_id


def json_object(text):
    text = (text or "").strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text.removeprefix("```json\n").removesuffix("```")
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def workflow_path(root, name):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(
            "Workflow names must use lower-case letters, digits, and underscores."
        )
    return Path(root) / "workflows" / f"{name}.json"


def validate_agents(agents):
    if not isinstance(agents, list) or not agents:
        raise ValueError("Each stage requires at least one agent.")
    names = set()
    for agent in agents:
        fields = ("name", "system_prompt", "user_prompt_template")
        if not isinstance(agent, dict) or any(
            not isinstance(agent.get(field), str) or not agent[field].strip()
            for field in fields
        ):
            raise ValueError(
                "Every agent requires a name, system prompt, and user template."
            )
        names.add(agent["name"])
        parts = list(Formatter().parse(agent["user_prompt_template"]))
        if not any(field == "text" for _, field, _, _ in parts) or any(
            field is not None and (field != "text" or spec or conversion)
            for _, field, spec, conversion in parts
        ):
            raise ValueError(
                "Agent templates must use {text} and no other replacement fields."
            )
    if len(names) != len(agents):
        raise ValueError("Agent names must be unique within a stage.")
    return names


def validate_workflow(workflow, content_agents, instruction_agents):
    content_names = validate_agents(content_agents)
    instruction_names = validate_agents(instruction_agents)
    routes = workflow.get("routes", {})
    if not isinstance(routes, dict) or any(
        content not in content_names
        or not isinstance(targets, list)
        or not targets
        or any(
            not isinstance(target, str) or target not in instruction_names
            for target in targets
        )
        for content, targets in routes.items()
    ):
        raise ValueError("Routes must refer to existing agents in both stages.")
    goals = workflow.get("refinements", {})
    if not isinstance(goals, dict) or any(
        not re.fullmatch(r"[a-z][a-z0-9_]*", label)
        or not isinstance(goal, str)
        or not goal.strip()
        for label, goal in goals.items()
    ):
        raise ValueError("Refinements must map lower-case labels to nonempty goals.")


def load_workflow(root, name):
    path = workflow_path(root, name)
    return json_object(path.read_text(encoding="utf-8")) if path.is_file() else {}


async def design_workflow(specification, complete):
    design = json_object(
        await complete(
            "Design a text-only AgentInstruct workflow. Treat the user message as a description of a skill. "
            "Return JSON with content_agents, instruction_agents, routes, and refinements. "
            "Each agent has name, system_prompt, and user_prompt_template using only the {text} placeholder. "
            "Use two to six agents per stage. Instruction agents must output pairs using Instruction: and Answer:. "
            "Routes maps each content agent name to a list of instruction agent names. "
            "Refinements maps lower-case goal IDs to text. Keep every produced task self-contained. "
            "Use only the requested skill and forbid instructions to invoke external tools or side effects.",
            specification,
        )
    )
    allowed = {"content_agents", "instruction_agents", "routes", "refinements"}
    workflow = {key: value for key, value in design.items() if key in allowed}
    validate_workflow(
        workflow, workflow.get("content_agents"), workflow.get("instruction_agents")
    )
    return workflow


def main():
    parser = argparse.ArgumentParser(
        description="Generate an AgentInstruct workflow from a skill specification."
    )
    parser.add_argument("name", help="Workflow identifier")
    parser.add_argument(
        "specification", type=Path, help="Plain-text skill specification"
    )
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--model", type=openrouter_model_id, default=DEFAULT_MODEL)
    args = parser.parse_args()
    load_dotenv()
    try:
        path = workflow_path(args.config_dir, args.name)
        if path.exists():
            raise FileExistsError(f"Workflow already exists at {path}")
        specification = args.specification.read_text(encoding="utf-8").strip()
        if not specification:
            raise ValueError("The skill specification is empty.")

        async def complete(system, user):
            return await async_chat_completion(system, user, model=args.model)

        workflow = asyncio.run(design_workflow(specification, complete))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as output:
            json.dump(workflow, output, indent=2, ensure_ascii=False)
            output.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(path)
