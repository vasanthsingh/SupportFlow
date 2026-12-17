"""LLM providers: Google Gemini and a deterministic simulation provider.

Both implement ``app.harness.llm.LLMProvider``. The simulation provider exists so the
whole system runs and is testable without an API key. It is always labelled
``simulation``: its "model output" is produced by the deterministic heuristics in
``app.agent.planner``, and its token counts are estimates (characters / 4).
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Any

from pydantic import BaseModel

from app.harness.errors import AuthenticationError, DependencyError, ModelError
from app.harness.llm import LLMRawResponse, LLMUsage, RateLimitedError


class GeminiProvider:
    name = "gemini"
    simulated = False

    def __init__(self, api_key: str, model: str, embedding_model: str, embedding_dims: int = 768) -> None:
        from google import genai  # imported lazily: not needed in simulation mode

        self._genai = genai
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self._embedding_model = embedding_model
        self.embedding_dims = embedding_dims

    @property
    def embedding_model(self) -> str:
        return f"{self._embedding_model}:{self.embedding_dims}"

    def _map_error(self, exc: Exception) -> Exception:
        from google.genai import errors

        if isinstance(exc, errors.APIError):
            code = getattr(exc, "code", 0) or 0
            if code == 429:
                return RateLimitedError(f"Gemini rate limited: {exc}")
            if code in (401, 403):
                return AuthenticationError(f"Gemini rejected credentials ({code})")
            if code >= 500:
                return DependencyError(f"Gemini server error {code}")
            return ModelError(f"Gemini request rejected ({code}): {str(exc)[:200]}")
        return exc

    async def generate_json(self, *, task: str, system: str, prompt: str, schema: type[BaseModel], context: dict[str, Any]) -> LLMRawResponse:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.1,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
        )
        try:
            resp = await self.client.aio.models.generate_content(model=self.model, contents=prompt, config=config)
        except Exception as exc:  # noqa: BLE001
            raise self._map_error(exc) from exc
        meta = resp.usage_metadata
        usage = LLMUsage(
            prompt_tokens=(meta.prompt_token_count or 0) if meta else 0,
            completion_tokens=(meta.candidates_token_count or 0) if meta else 0,
            total_tokens=(meta.total_token_count or 0) if meta else 0,
            model=self.model,
            provider=self.name,
        )
        return LLMRawResponse(text=resp.text or "", usage=usage)

    async def embed(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        from google.genai import types

        vectors: list[list[float]] = []
        for i in range(0, len(texts), 50):
            batch = texts[i:i + 50]
            try:
                resp = await self.client.aio.models.embed_content(
                    model=self._embedding_model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.embedding_dims),
                )
            except Exception as exc:  # noqa: BLE001
                raise self._map_error(exc) from exc
            vectors.extend(_normalize(list(e.values or [])) for e in resp.embeddings or [])
        return vectors


class SimulationProvider:
    """Deterministic stand-in for Gemini. Clearly labelled; never claims to be a real model."""

    name = "simulation"
    model = "deterministic-heuristics-v1"
    simulated = True
    embedding_dims = 384

    @property
    def embedding_model(self) -> str:
        return f"simulation-hashing:{self.embedding_dims}"

    async def generate_json(self, *, task: str, system: str, prompt: str, schema: type[BaseModel], context: dict[str, Any]) -> LLMRawResponse:
        from app.agent import planner as p

        await asyncio.sleep(0)  # keep it a real await point (cancellation/timeouts still apply)
        if task == "classify":
            out: BaseModel = p.heuristic_classify(
                context["subject"], context["body"], tier=context.get("tier", "standard"),
                unresolved_previous=context.get("unresolved_previous", 0),
            )
        elif task in ("plan_investigation", "decide_actions"):
            out = context["heuristic"](context["state"])
        elif task == "write_response":
            out = p.heuristic_response(context["state"])
        else:
            raise ModelError(f"Simulation provider has no behaviour for task '{task}'")
        text = out.model_dump_json()
        usage = LLMUsage(
            prompt_tokens=(len(system) + len(prompt)) // 4,
            completion_tokens=len(text) // 4,
            total_tokens=(len(system) + len(prompt) + len(text)) // 4,
            model=self.model,
            provider=self.name,
        )
        return LLMRawResponse(text=text, usage=usage)

    async def embed(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        return [hashing_embedding(t, self.embedding_dims) for t in texts]


# ---------------------------------------------------------------- local embeddings
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "be", "it", "my", "i", "you",
         "your", "we", "our", "with", "this", "that", "at", "by", "from", "as", "if", "can", "not", "have", "has", "will"}


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s", "ly"):
        if len(word) > 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def hashing_embedding(text: str, dims: int = 384) -> list[float]:
    """Feature-hashing embedding (unigrams + bigrams). Lexical, not semantic: it is the
    clearly-labelled offline substitute for a real embedding model."""
    tokens = [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]
    features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
    vec = [0.0] * dims
    for feat in features:
        h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
        vec[h % dims] += 1.0 if (h >> 40) & 1 else -1.0
    return _normalize(vec)


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec
