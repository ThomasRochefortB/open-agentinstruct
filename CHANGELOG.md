# Changelog

## Unreleased

- Route all chat completions through OpenRouter and configure access with `OPENROUTER_API_KEY`.

## 0.1.1 — 2026-11-02

- Resolve audited dependencies and enforce patched runtime minimums, including the compatible LiteLLM 1.103.8 backport.
- Require Python 3.11 or later and use importlib.resources for package data.
- Validate Python 3.11–3.14, distribution installs and release tags before publishing tested artifacts through PyPI trusted publishing.
