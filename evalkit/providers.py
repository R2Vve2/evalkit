"""Model providers behind one interface.

Model spec strings:
    anthropic:claude-opus-5-5         Claude via the official Anthropic SDK (ANTHROPIC_API_KEY or `ant auth login`)
    ollama:qwen2.5:1.5b               a local model served by Ollama (OpenAI-compatible endpoint)
    openai-compat:<model>@<base_url>  any OpenAI-compatible server (vLLM, LM Studio, llama.cpp, ...)
    mock:echo | mock:<json file>      deterministic offline provider for tests and CI
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False
    stop_reason: str | None = None
    error: str | None = None


@dataclass
class Request:
    prompt: str
    system: str | None = None
    max_tokens: int = 1024
    effort: str | None = None  # Claude: low | medium | high | xhigh | max
    extra: dict = field(default_factory=dict)

    def key(self, model: str) -> str:
        blob = json.dumps({"m": model, "p": self.prompt, "s": self.system, "t": self.max_tokens,
                           "e": self.effort, "x": self.extra}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()


class Provider(Protocol):
    name: str

    def complete(self, req: Request) -> Completion: ...


class AnthropicProvider:
    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.name = f"anthropic:{model}"

    def complete(self, req: Request) -> Completion:
        kwargs = {"model": self.model, "max_tokens": req.max_tokens,
                  "messages": [{"role": "user", "content": req.prompt}]}
        if req.system:
            kwargs["system"] = req.system
        if req.effort:
            kwargs["output_config"] = {"effort": req.effort}
        t0 = time.perf_counter()
        try:
            msg = self.client.messages.create(**kwargs)
        except self.anthropic.APIStatusError as e:
            return Completion("", latency_s=time.perf_counter() - t0, error=f"{e.status_code}: {e.message}")
        except self.anthropic.APIConnectionError as e:
            return Completion("", latency_s=time.perf_counter() - t0, error=f"connection: {e}")
        text = "".join(b.text for b in msg.content if b.type == "text")
        return Completion(text, msg.usage.input_tokens, msg.usage.output_tokens, time.perf_counter() - t0,
                          stop_reason=msg.stop_reason)


class OpenAICompatProvider:
    """Chat-completions over HTTP: Ollama, vLLM, LM Studio, llama.cpp server and similar."""

    def __init__(self, model: str, base_url: str, api_key: str | None = None, timeout: float = 120):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout
        self.name = f"{base_url}:{model}"

    def complete(self, req: Request) -> Completion:
        messages = ([{"role": "system", "content": req.system}] if req.system else []) + [
            {"role": "user", "content": req.prompt}]
        body = {"model": self.model, "messages": messages, "max_tokens": req.max_tokens, "temperature": 0,
                **req.extra}
        t0 = time.perf_counter()
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=self.headers,
                           timeout=self.timeout)
            r.raise_for_status()
        except httpx.HTTPError as e:
            return Completion("", latency_s=time.perf_counter() - t0, error=str(e))
        data = r.json()
        usage = data.get("usage") or {}
        choice = data["choices"][0]
        return Completion(choice["message"].get("content") or "", usage.get("prompt_tokens", 0),
                          usage.get("completion_tokens", 0), time.perf_counter() - t0,
                          stop_reason=choice.get("finish_reason"))


class MockProvider:
    """Offline provider. `responses` maps prompt -> answer (exact match first, then substring);
    `default` is returned otherwise ("echo" returns the prompt)."""

    def __init__(self, responses: dict[str, str] | None = None, default: str = "echo", name: str = "mock"):
        self.responses = responses or {}
        self.default = default
        self.name = name
        self.calls = 0

    def complete(self, req: Request) -> Completion:
        self.calls += 1
        text = self.responses.get(req.prompt)
        if text is None:
            text = next((v for k, v in self.responses.items() if k in req.prompt), None)
        if text is None:
            text = req.prompt if self.default == "echo" else self.default
        return Completion(text, len(req.prompt.split()), len(text.split()), 0.0, stop_reason="end_turn")


def get_provider(spec: str) -> Provider:
    kind, _, rest = spec.partition(":")
    if kind == "anthropic":
        return AnthropicProvider(rest or "claude-opus-5-5")
    if kind == "ollama":
        base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return OpenAICompatProvider(rest, base)
    if kind == "openai-compat":
        model, _, base = rest.partition("@")
        return OpenAICompatProvider(model, base, os.environ.get("OPENAI_COMPAT_API_KEY"))
    if kind == "mock":
        if rest in ("", "echo"):
            return MockProvider(name=spec)
        return MockProvider(json.loads(Path(rest).read_text(encoding="utf-8")), default="", name=spec)
    raise ValueError(f"unknown provider spec {spec!r}")


class CachedProvider:
    """SQLite response cache: re-running an unchanged suite costs nothing and is reproducible."""

    def __init__(self, inner: Provider, path: str | Path = ".evalkit_cache.sqlite"):
        self.inner, self.name = inner, inner.name
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")

    def complete(self, req: Request) -> Completion:
        k = req.key(self.name)
        with self.lock:
            row = self.db.execute("SELECT v FROM cache WHERE k = ?", (k,)).fetchone()
        if row:
            c = Completion(**json.loads(row[0]))
            c.cached = True
            return c
        c = self.inner.complete(req)
        if c.error is None:
            with self.lock:
                self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (k, json.dumps(c.__dict__)))
                self.db.commit()
        return c
