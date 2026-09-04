"""Provider-agnostic LLM client. Checks and fixes depend on this protocol only."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from calibrion.config import load_config


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def complete(self, prompt: str, system: str | None = None, **kw) -> str: ...

    def batch(self, prompts: list[str], system: str | None = None, **kw) -> list[str]: ...


class LiteLLMClient:
    """Default client: any provider litellm supports, using the user's own keys."""

    def __init__(self, model: str, **defaults):
        try:
            import litellm  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'calibrion[llm]' to use LLM-based components") from e
        self.model = model
        self.defaults = {"temperature": 0.0, **defaults}

    def complete(self, prompt: str, system: str | None = None, **kw) -> str:
        import litellm

        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        resp = litellm.completion(model=self.model, messages=messages, **{**self.defaults, **kw})
        return resp.choices[0].message.content or ""

    def batch(self, prompts: list[str], system: str | None = None, **kw) -> list[str]:
        # Sequential for now. Concurrency belongs in one place, here, once we need it.
        return [self.complete(p, system=system, **kw) for p in prompts]


def get_llm(model: str | None = None) -> LLMClient | None:
    """Return the configured client, or None if no model is configured."""
    model = model or load_config().llm_model
    if not model:
        return None
    return LiteLLMClient(model)
