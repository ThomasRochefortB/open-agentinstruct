![1-8d2861cb](https://github.com/user-attachments/assets/2717bf2a-8f6a-4043-9538-8b832118798c)
# open-agentinstruct

An open-source recreation of the [AgentInstruct](https://arxiv.org/pdf/2407.03502v1) agentic workflow.

`open-agentinstruct` uses [OpenRouter chat models](https://openrouter.ai/models) to generate synthetic data from seed data in three steps.
- **Content Transformation**: Transforms text content using various agent configurations.
- **Instruction Generation**: Generates instructions based on transformed content.
- **Instruction Refinement**: Refines generated instructions to enhance complexity and challenge.

## Table of Contents
- [Supported tasks](#supported-tasks)
- [Supported seed datasets](#supported-seed-datasets)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Example of generated data](#example-of-generated-data)
- [Project Structure](#project-structure)

## Supported tasks
The AgentInstruct paper implements the following tasks which are all implemented in open-agentinstruct:

- Reading Comprehension
- Open Domain Question Answering
- Text Modification
- Web Agent
- Brain Teaser
- Analytical Reasoning
- Multiple Choice Questions
- Data To Text
- Fermi
- Coding
- Text Extraction
- Text Classification
- Retrieval Augmented Generation
- Tool Use
- Creative Content Generation
- Few Shot Reasoning
- Conversation


## Supported seed datasets
- Any HF datasets:
    - The AgentInstruct paper uses the following:
        - [Knowledge Pile](https://huggingface.co/datasets/Query-of-CC/Knowledge_Pile)
        - [AutoMathText](https://huggingface.co/datasets/math-ai/AutoMathText)
        - subset of [openstax](https://huggingface.co/datasets/crumb/openstax-text)
        - subset Apache 2.0 from [codeparrot/github-code-clean](https://huggingface.co/datasets/codeparrot/github-code-clean)
- Any set of user-provided seed `.pdf`s

## Features
- OpenRouter chat models

## Security and supported Python versions

Use Python 3.11–3.14. Reproducible development installs use
`uv sync --locked --all-extras --group dev`. See [SECURITY.md](SECURITY.md) and
[the release/security guide](docs/security.md). PyPI publishing requires verified
trusted-publisher setup and is explicitly blocked until that setup is complete.
The already-published 0.1.0 release does not receive source changes automatically.

## Installation

**Option 1: Install from PyPI (Recommended for users)**

Once the package is published, you can install it directly using pip:

```sh
pip install open-agentinstruct
```

**Option 2: Install from source (For developers)**

1.  Clone the repository:
    ```sh
    git clone https://github.com/ThomasRochefortB/open-agentinstruct.git
    cd open-agentinstruct
    ```

2.  Create a virtual environment (recommended):
    ```sh
    python -m venv .venv
    source .venv/bin/activate # On Windows use `.venv\Scripts\activate`
    ```

3.  Install the package in editable mode along with development dependencies:
    ```sh
    pip install -e ".[dev]"
    ```

## Usage

Set `OPENROUTER_API_KEY` in your environment or in a local `.env` file based on
`.env.example`. [Create an OpenRouter API key](https://openrouter.ai/keys).

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key
```

Pass an OpenRouter model ID with `--model` or set `OAI_MODEL` to make it your
default. The built-in default is `openai/gpt-4o-mini`. If you previously used a
local vLLM model or a provider-specific model alias, select an ID from the
[OpenRouter model catalog](https://openrouter.ai/models).

```sh
# Basic usage with a Hugging Face dataset
open-agentinstruct-generate --dataset-names <hf/datasetname> --task-name <your_task_name>

# Example: Generate reading comprehension data from the first 100 chunks of openstax
open-agentinstruct-generate --dataset-names "crumb/openstax-text" --task-name reading_comprehension --max-chunks 100

# Generate data for all tasks from the specified dataset, processing max 100 chunks, skipping refinement, including content
open-agentinstruct-generate --dataset-names "crumb/openstax-text:text:train:20000" --model openrouter/auto --max-chunks 100 --output-dir ./output

# Example: Generate data for all tasks from a PDF directory, including original content
open-agentinstruct-generate --pdf-dir path/to/your/pdfs --all-tasks --include-content

# See all available options
open-agentinstruct-generate --help
```

Generated data will be saved to `./data/generated_data/<task_name>.jsonl` by default.

## Generate and verify training data

Reading-comprehension generation routes each passage type to suitable question
agents. Its refinement step can create a harder question, remove information
needed to answer it, or change the correct answer by editing the passage. An
independent review checks the answer after each candidate is generated. For
answerable reading-comprehension tasks, the review must quote supporting text
verbatim from the passage. Multiple-choice review requires one correct option.

```sh
open-agentinstruct-generate --pdf-dir ./seeds --task-name reading_comprehension \
  --seed 42 --max-chunks 30 --refinement-rounds 1 --audit-dir ./audit
```

Use `--review-model` to select a separate OpenRouter model for verification, or
`--review-all` to extend semantic review to other skills. Audit JSONL contains
per-seed acceptance and rejection counts, review flags, model request counts,
and any token and dollar usage returned by OpenRouter. `--request-budget` caps
logical model requests per seed, including review. Individual HTTP retries are
handled by the adapter. A seed cap that is too low can omit valid candidates
when the verifier cannot run. Review flags are signals for human inspection.

The `tool_use` and `web_agent` tasks emit multi-turn messages with tool calls and
results. Their tools run locally and are limited to arithmetic and searching or
opening numbered seed passages. Web tasks use a simulated document collection.
Other tasks continue to emit standard user and assistant messages.

## Generate a workflow for a new skill

Describe the skill and the training examples it needs in a plain-text file.
The workflow command asks OpenRouter for agent prompts, routing, and refinement
goals, validates the resulting configuration, and writes it for reuse.

```sh
open-agentinstruct-workflow fractions skill.txt --config-dir ./custom
open-agentinstruct-generate --pdf-dir ./seeds --task-name fractions \
  --agent-config-path ./custom --review-all
```

## Run a fine-tuning comparison

The experiment commands accept generated chat JSONL and legacy
`instruction`/`answer` JSONL. Split by seed and keep pages from each PDF together.
For datasets with a document identifier in every row’s metadata, pass
`--group-by document_id` to both commands. Use a separate held-out set when
measuring performance on real tasks.

```sh
open-agentinstruct-experiment split ./data/generated_data/reading_comprehension.jsonl ./split

# To generate a control, use the same model and training seeds as the workflow
# run. Give each run its own cache and output directory.
open-agentinstruct-generate --pdf-dir ./training-seeds --task-name reading_comprehension \
  --single-prompt --seed 42 --cache-dir ./.control-cache --output-dir ./control

# Install the optional training stack in the environment used for experiments.
pip install 'torch>=2.6,<3' 'transformers>=5,<6'
open-agentinstruct-experiment run --model /path/to/causal-model \
  --train ./workflow/reading_comprehension.jsonl --test ./held-out.jsonl \
  --baseline ./control/reading_comprehension.jsonl \
  --steps 100 --output-dir ./experiment
```

Each training arm starts from the same base checkpoint and runs the same number
of optimizer steps. The command saves the resulting checkpoints and reports
exact match, token F1, and the number of training tokens processed. Tool
conversations are scored on the final answer given the reference history. Use
`--revision` to pin a remote checkpoint and `--device` to select the hardware.
