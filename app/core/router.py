"""Model routing: transparent rule router (v1) and semantic similarity router with fallback."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

import numpy as np

from app.core.config import RouteDefinition, RoutesConfig
from app.core.embedder import Embedder, cosine_similarity
from app.schemas.chat import ChatMessage

_CODE_FENCE_RE = re.compile(r"```|`[^`]{12,}`")
_SIMPLE_INTENT_PREFIXES = (
    "extract ",
    "fix grammar",
    "correct grammar",
    "classify ",
    "convert ",
    "translate ",
    "summarize ",
    "tag this",
    "rewrite this sentence",
    "what is the capital of",
    "format ",
)


def normalize_conversation_context(messages: list[ChatMessage]) -> str:
    """Build a normalized conversation string for routing and cache identity.

    Preserves multi-turn structure so identical final user messages in different
    conversations do not collapse into the same cache key or routing signature.
    """
    parts: list[str] = []
    for msg in messages:
        text = " ".join(msg.text_content().split())
        if text:
            parts.append(f"{msg.role}: {text}")
    return "\n".join(parts)


def compute_context_signature(
    messages: list[ChatMessage],
    model_version: str,
    temperature: float,
    max_tokens: int | None,
    top_p: float | None,
) -> str:
    """Hash normalized conversation + generation settings for exact cache identity."""
    payload = {
        "messages": [
            {"role": m.role, "content": " ".join(m.text_content().split())}
            for m in messages
        ],
        "model_version": model_version,
        "temperature": round(float(temperature), 4),
        "max_tokens": max_tokens,
        "top_p": round(float(top_p), 4) if top_p is not None else None,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class RouteDecision:
    """Observable outcome of the model router."""

    selected_model: str
    selected_provider: str
    route_name: str
    confidence: float
    reason: str
    used_fallback: bool
    strategy: str  # "explicit" | "rule" | "semantic" | "heuristic" | "fallback"
    route_scores: dict[str, float] = field(default_factory=dict)


class RuleRouter:
    """Transparent v1 rule-based router (Milestone 2 baseline)."""

    def __init__(self, config: RoutesConfig) -> None:
        self._config = config
        self._simple_route = self._find_route("simple_utility")
        self._complex_route = self._find_route("complex_reasoning")

    def _find_route(self, name: str) -> RouteDefinition | None:
        for route in self._config.routes:
            if route.name == name:
                return route
        return None

    def route(
        self,
        messages: list[ChatMessage],
        requested_model: str = "auto",
    ) -> RouteDecision:
        if requested_model and requested_model != "auto":
            return RouteDecision(
                selected_model=requested_model,
                selected_provider="primary",
                route_name="explicit",
                confidence=1.0,
                reason=f"explicit_model_requested:{requested_model}",
                used_fallback=False,
                strategy="explicit",
            )

        context = normalize_conversation_context(messages)
        latest_user = ""
        for msg in reversed(messages):
            if msg.role == "user":
                latest_user = msg.text_content().strip().lower()
                break

        heuristics = self._config.heuristics
        if heuristics.code_block_routes_to_complex and _CODE_FENCE_RE.search(context):
            return self._decision_for(
                self._complex_route,
                confidence=0.92,
                reason="heuristic:code_block_detected",
                strategy="rule",
            )

        if len(context) >= heuristics.complex_min_chars:
            return self._decision_for(
                self._complex_route,
                confidence=0.88,
                reason=f"heuristic:long_context_chars>={heuristics.complex_min_chars}",
                strategy="rule",
            )

        if len(messages) >= heuristics.complex_min_messages:
            return self._decision_for(
                self._complex_route,
                confidence=0.85,
                reason=f"heuristic:multi_turn_messages>={heuristics.complex_min_messages}",
                strategy="rule",
            )

        lowered_context = context.lower()
        for keyword in heuristics.complex_keywords:
            if keyword in lowered_context:
                return self._decision_for(
                    self._complex_route,
                    confidence=0.90,
                    reason=f"heuristic:complex_keyword:{keyword}",
                    strategy="rule",
                )

        if len(latest_user) <= 240 and any(latest_user.startswith(p) for p in _SIMPLE_INTENT_PREFIXES):
            return self._decision_for(
                self._simple_route,
                confidence=0.86,
                reason="rule:simple_utility_prefix",
                strategy="rule",
            )

        return RouteDecision(
            selected_model=self._config.default_fallback_model,
            selected_provider="primary",
            route_name="fallback",
            confidence=0.0,
            reason="rule:ambiguous_default_fallback",
            used_fallback=True,
            strategy="fallback",
        )

    def _decision_for(
        self,
        route: RouteDefinition | None,
        confidence: float,
        reason: str,
        strategy: str,
    ) -> RouteDecision:
        if route is None:
            return RouteDecision(
                selected_model=self._config.default_fallback_model,
                selected_provider="primary",
                route_name="fallback",
                confidence=confidence,
                reason=f"{reason}:route_missing_fallback",
                used_fallback=True,
                strategy="fallback",
            )
        return RouteDecision(
            selected_model=route.target_model,
            selected_provider=route.provider,
            route_name=route.name,
            confidence=confidence,
            reason=reason,
            used_fallback=False,
            strategy=strategy,
        )


class SemanticRouter:
    """Combines precomputed route-example embeddings, heuristics, and safe fallback.

    At startup, example prompts for each route are embedded once and stored in memory.
    Incoming requests are scored against every route (max similarity to route examples),
    combined with deterministic safety heuristics. Ambiguous or low-confidence requests
    fall back to `default_fallback_model`.
    """

    def __init__(self, config: RoutesConfig, embedder: Embedder) -> None:
        self._config = config
        self._embedder = embedder
        self._rule_router = RuleRouter(config)
        self._route_examples: dict[str, list[np.ndarray]] = {}
        self._routes_by_name: dict[str, RouteDefinition] = {}
        self._precompute_routes()

    def _precompute_routes(self) -> None:
        for route in self._config.routes:
            self._routes_by_name[route.name] = route
            if route.examples:
                self._route_examples[route.name] = self._embedder.embed_batch(list(route.examples))
            else:
                self._route_examples[route.name] = []

    def score_text(self, text: str, query_vector: np.ndarray | None = None) -> dict[str, float]:
        """Compute maximum cosine similarity between text and each route's examples."""
        vec = query_vector if query_vector is not None else self._embedder.embed(text)
        scores: dict[str, float] = {}
        for route_name, example_vecs in self._route_examples.items():
            if not example_vecs:
                scores[route_name] = 0.0
                continue
            best = max(cosine_similarity(vec, ex_vec) for ex_vec in example_vecs)
            scores[route_name] = round(best, 4)
        return scores

    def route(
        self,
        messages: list[ChatMessage],
        requested_model: str = "auto",
        query_vector: np.ndarray | None = None,
    ) -> RouteDecision:
        if requested_model and requested_model != "auto":
            return RouteDecision(
                selected_model=requested_model,
                selected_provider="primary",
                route_name="explicit",
                confidence=1.0,
                reason=f"explicit_model_requested:{requested_model}",
                used_fallback=False,
                strategy="explicit",
            )

        context = normalize_conversation_context(messages)
        heuristics = self._config.heuristics
        lowered = context.lower()

        # Strong safety heuristics upgrade risky/complex requests immediately.
        complex_route = self._routes_by_name.get("complex_reasoning")
        if heuristics.code_block_routes_to_complex and _CODE_FENCE_RE.search(context):
            return self._heuristic_complex(complex_route, "heuristic:code_block_detected")
        if len(context) >= heuristics.complex_min_chars:
            return self._heuristic_complex(
                complex_route,
                f"heuristic:long_context_chars>={heuristics.complex_min_chars}",
            )
        if len(messages) >= heuristics.complex_min_messages:
            return self._heuristic_complex(
                complex_route,
                f"heuristic:multi_turn_messages>={heuristics.complex_min_messages}",
            )
        for keyword in heuristics.complex_keywords:
            if keyword in lowered:
                return self._heuristic_complex(
                    complex_route,
                    f"heuristic:complex_keyword:{keyword}",
                )

        # For semantic routing, compare the latest user turn (or full context if short).
        probe = context
        for msg in reversed(messages):
            if msg.role == "user" and msg.text_content().strip():
                probe = msg.text_content().strip()
                break

        scores = self.score_text(probe, query_vector=query_vector)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ranked:
            return RouteDecision(
                selected_model=self._config.default_fallback_model,
                selected_provider="primary",
                route_name="fallback",
                confidence=0.0,
                reason="semantic:no_routes_configured",
                used_fallback=True,
                strategy="fallback",
                route_scores=scores,
            )

        best_name, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = best_score - second_score

        if (
            best_score >= self._config.router_confidence_threshold
            and margin >= self._config.router_confidence_margin
        ):
            best_route = self._routes_by_name[best_name]
            return RouteDecision(
                selected_model=best_route.target_model,
                selected_provider=best_route.provider,
                route_name=best_route.name,
                confidence=best_score,
                reason=f"semantic_match:{best_name}:score={best_score:.3f}:margin={margin:.3f}",
                used_fallback=False,
                strategy="semantic",
                route_scores=scores,
            )

        return RouteDecision(
            selected_model=self._config.default_fallback_model,
            selected_provider="primary",
            route_name="fallback",
            confidence=best_score,
            reason=(
                f"low_confidence_fallback:best={best_name}:{best_score:.3f}"
                f"<threshold={self._config.router_confidence_threshold:.3f}"
                f"_or_margin={margin:.3f}<{self._config.router_confidence_margin:.3f}"
            ),
            used_fallback=True,
            strategy="fallback",
            route_scores=scores,
        )

    def _heuristic_complex(
        self, complex_route: RouteDefinition | None, reason: str
    ) -> RouteDecision:
        if complex_route is None:
            return RouteDecision(
                selected_model=self._config.default_fallback_model,
                selected_provider="primary",
                route_name="fallback",
                confidence=1.0,
                reason=reason,
                used_fallback=True,
                strategy="heuristic",
            )
        return RouteDecision(
            selected_model=complex_route.target_model,
            selected_provider=complex_route.provider,
            route_name=complex_route.name,
            confidence=1.0,
            reason=reason,
            used_fallback=False,
            strategy="heuristic",
        )
