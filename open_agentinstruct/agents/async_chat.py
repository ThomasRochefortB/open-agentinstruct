import asyncio
import os
import random

import aiohttp


DEFAULT_MODEL = "openai/gpt-4o-mini"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


def openrouter_model_id(model):
    if model == "gpt-4o-mini":
        return DEFAULT_MODEL
    if model.startswith("hosted_vllm/") or "/" not in model:
        raise ValueError("Use an OpenRouter model ID such as openai/gpt-4o-mini.")
    return model


def get_openrouter_api_key():
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY to an OpenRouter API key.")
    return key


async def async_chat_completion(
    system_prompt,
    user_prompt,
    model=DEFAULT_MODEL,
    max_retries=3,
    *,
    session=None,
    on_usage=None,
):
    """Return trimmed OpenRouter text, or None if the request fails."""
    payload = {
        "model": openrouter_model_id(model),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.3,
    }
    headers = {"Authorization": f"Bearer {get_openrouter_api_key()}"}

    if session is None:
        async with aiohttp.ClientSession() as client:
            return await _complete(client, headers, payload, max_retries, on_usage)
    return await _complete(session, headers, payload, max_retries, on_usage)


async def _complete(session, headers, payload, max_retries, on_usage):
    for attempt in range(max_retries):
        retry_after = 0
        try:
            async with session.post(
                OPENROUTER_CHAT_URL,
                headers=headers,
                json=payload,
                allow_redirects=False,
            ) as response:
                delay = response.headers.get("Retry-After", "")
                if delay.isdecimal():
                    retry_after = int(delay)
                status = response.status
                if status == 200:
                    body = await response.json()
                    if on_usage is not None and isinstance(body.get("usage"), dict):
                        on_usage(body["usage"])
                    error = body.get("error")
                    if not error:
                        choice = body["choices"][0]
                        content = choice["message"]["content"]
                        if (
                            isinstance(content, str)
                            and choice.get("finish_reason") != "error"
                            and (text := content.strip())
                        ):
                            return text
                        raise ValueError("Missing completion text")
                    status = error.get("code")

                if not isinstance(status, int):
                    raise ValueError("Invalid error code")
                failure = f"OpenRouter request failed (status {status})."
                if not (
                    status in (408, 429)
                    or 500 <= status < 600
                    or (status == 402 and retry_after)
                ):
                    print(failure)
                    return None
        except (aiohttp.ClientError, TimeoutError) as exc:
            failure = f"OpenRouter request failed ({type(exc).__name__})."
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            failure = "OpenRouter returned an invalid or empty completion."

        if attempt + 1 == max_retries:
            print(failure)
        else:
            backoff = 2**attempt
            wait = max(retry_after, backoff + random.uniform(0, backoff * 0.1))
            print(f"{failure} Retrying in {wait:.2f} seconds.")
            await asyncio.sleep(wait)
    return None
