"""Thin LLM client supporting Anthropic and Google Gemini with exponential-backoff retries."""

from __future__ import annotations

import os
import time

import requests

AGENT_A_URL = "http://127.0.0.1:8000/chat"


class MissingAPIKeyError(RuntimeError):
    """Raised when no supported LLM API key is configured in the environment."""


def _detect_provider() -> str:
    explicit = os.getenv("DUB_LLM_PROVIDER", "").strip().lower()
    if explicit in {"anthropic", "gemini"}:
        return explicit
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    raise MissingAPIKeyError(
        "No LLM API key configured. Set ANTHROPIC_API_KEY or GEMINI_API_KEY."
    )


def _complete_anthropic(system: str, user: str) -> str:
    import anthropic

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise MissingAPIKeyError("ANTHROPIC_API_KEY is not set.")

    client = anthropic.Anthropic(api_key=api_key)
    model = os.getenv("DUB_LLM_MODEL", "claude-sonnet-4-5")
    resp = client.messages.create(
        model=model,
        max_tokens=4000,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return resp.content[0].text


def _complete_gemini(system: str, user: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise MissingAPIKeyError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.")

    model = os.getenv("DUB_LLM_MODEL", "gemini-2.5-flash")
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=4000,
            ),
        )
        return resp.text or ""
    except ImportError:
        import google.generativeai as genai_legacy

        genai_legacy.configure(api_key=api_key)
        gen_model = genai_legacy.GenerativeModel(
            model_name=model,
            system_instruction=system,
        )
        resp = gen_model.generate_content(user)
        return resp.text or ""


def complete(system: str, user: str, retries: int = 5) -> str:
    """Call the configured LLM provider with exponential backoff retries."""
    provider = _detect_provider()
    delay = 2
    for attempt in range(retries):
        try:
            if provider == "anthropic":
                return _complete_anthropic(system, user)
            return _complete_gemini(system, user)
        except MissingAPIKeyError:
            raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("Unreachable retry loop exit in llm.complete")


def ask_agent_a(message):

    try:
        response = requests.post(
            AGENT_A_URL,
            json={"message": message},
            timeout=300
        )

        response.raise_for_status()

        return response.json()["reply"]

    except requests.RequestException as error:
        return f"Agent A connection failed: {error}"


if __name__ == "__main__":

    answer = ask_agent_a(
        "Calculate 125 multiplied by 48"
    )

    print("Agent A:", answer)
