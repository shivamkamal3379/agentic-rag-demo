"""Provider-agnostic LLM access.

Every LLM call in the project goes through `LLMClient`, which exposes two operations:
`structured()` (returns a validated Pydantic object) and `complete()` (returns text).
Keeping the surface this small makes the graph trivially testable with a scripted fake.
"""

from __future__ import annotations

from typing import Any, Protocol, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from core.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    model_name: str

    def structured(self, schema: type[T], messages: list[BaseMessage]) -> T: ...

    def complete(self, messages: list[BaseMessage]) -> str: ...


def build_chat_model(settings: Settings | None = None, model: str | None = None) -> BaseChatModel:
    s = settings or get_settings()
    name = model or s.llm_model
    if s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=name, temperature=s.llm_temperature, stream_usage=True)
    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=name, temperature=s.llm_temperature, max_tokens=1024)
    if s.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=name, temperature=s.llm_temperature, base_url=s.ollama_base_url)
    raise ValueError(f"Provider {s.llm_provider!r} has no chat model (use a fake client in tests)")


class LangChainLLM:
    """`LLMClient` backed by any LangChain chat model."""

    def __init__(self, chat_model: BaseChatModel, model_name: str):
        self.chat_model = chat_model
        self.model_name = model_name
        self._structured_cache: dict[type, Any] = {}

    def structured(self, schema: type[T], messages: list[BaseMessage]) -> T:
        runnable = self._structured_cache.get(schema)
        if runnable is None:
            runnable = self.chat_model.with_structured_output(schema)
            self._structured_cache[schema] = runnable
        result = runnable.invoke(messages)
        if isinstance(result, dict):  # some providers return dicts
            result = schema.model_validate(result)
        return result

    def complete(self, messages: list[BaseMessage]) -> str:
        out = self.chat_model.invoke(messages)
        content = out.content
        if isinstance(content, list):  # Anthropic content blocks
            content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        return str(content)


def get_llm(settings: Settings | None = None, model: str | None = None) -> LLMClient:
    s = settings or get_settings()
    name = model or s.llm_model
    if s.llm_provider == "custom":
        import importlib

        module, _, attr = s.llm_custom_factory.partition(":")
        if not module or not attr:
            raise ValueError("LLM_CUSTOM_FACTORY must look like 'package.module:factory'")
        return getattr(importlib.import_module(module), attr)(s, name)
    return LangChainLLM(build_chat_model(s, name), name)
