"""Unit tests for rule router, semantic router, heuristics, and safe fallback."""

from app.core.config import load_routes_config
from app.core.embedder import DeterministicHashEmbedder, cosine_similarity
from app.core.router import RuleRouter, SemanticRouter, normalize_conversation_context
from app.schemas.chat import ChatMessage


def test_cosine_similarity_bounds_and_zero_vector() -> None:
    embedder = DeterministicHashEmbedder(dimension=128)
    v1 = embedder.embed("Extract an email address from this text")
    v2 = embedder.embed("Extract an email address from this text")
    assert abs(cosine_similarity(v1, v2) - 1.0) < 1e-5
    assert cosine_similarity(v1, v1 * 0.0) == 0.0


def test_rule_router_selects_expected_models() -> None:
    cfg = load_routes_config("config/routes.yaml")
    router = RuleRouter(cfg)

    simple = router.route([ChatMessage(role="user", content="Extract an email address from hello@test.com")])
    assert simple.selected_model == "low-cost-model"
    assert simple.used_fallback is False

    code_block = router.route([ChatMessage(role="user", content="Review this:\n```python\nx = 1\n```")])
    assert code_block.selected_model == "strong-model"
    assert "code_block" in code_block.reason

    ambiguous = router.route([ChatMessage(role="user", content="Help me think through next steps.")])
    assert ambiguous.selected_model == cfg.default_fallback_model
    assert ambiguous.used_fallback is True


def test_semantic_router_matches_examples_and_falls_back_on_ambiguity() -> None:
    cfg = load_routes_config("config/routes.yaml")
    embedder = DeterministicHashEmbedder(dimension=384)
    router = SemanticRouter(cfg, embedder)

    exact_simple = router.route([ChatMessage(role="user", content="Extract an email address from this text")])
    assert exact_simple.selected_model == "low-cost-model"
    assert exact_simple.strategy == "semantic"

    exact_complex = router.route(
        [ChatMessage(role="user", content="Debug a race condition in a concurrent service")]
    )
    assert exact_complex.selected_model == "strong-model"

    ambiguous = router.route([ChatMessage(role="user", content="Banana nebula telescope purple")])
    assert ambiguous.selected_model == cfg.default_fallback_model
    assert ambiguous.used_fallback is True

    explicit = router.route(
        [ChatMessage(role="user", content="Fix grammar in this sentence")],
        requested_model="custom-pinned-model",
    )
    assert explicit.selected_model == "custom-pinned-model"
    assert explicit.strategy == "explicit"


def test_normalize_context_preserves_multi_turn_identity() -> None:
    conv_a = [
        ChatMessage(role="user", content="We are discussing billing."),
        ChatMessage(role="user", content="Yes, proceed."),
    ]
    conv_b = [
        ChatMessage(role="user", content="We are discussing account deletion."),
        ChatMessage(role="user", content="Yes, proceed."),
    ]
    assert normalize_conversation_context(conv_a) != normalize_conversation_context(conv_b)
