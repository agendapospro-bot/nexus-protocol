"""
antigravity/core/graph/protocol_tree.py
Grafo principal de LangGraph con Protocol Tree determinista.

Flujo:
  ┌──────────┐
  │  START   │
  └────┬─────┘
       ▼
  Circuit Breaker ──(tripped)──▶ END (FAILED)
       │ (ok)
       ▼
  Router (7B) ── decide fase ──┐
       │                       │
  ┌────┴────┬──────────┬───────┴───────┬────────────┐
  ▼         ▼          ▼               ▼            ▼
 Spec    Spec       Developer      Code          Test
 Draft   Review    (70B/DSC)     Reviewer       Runner
 (70B)   (70B)                    (70B)        (System)
  │         │          │              │            │
  └────┬────┴──────────┴──────┬───────┴────────────┘
       ▼                      ▼
  Context Compressor    Builder / Signer (System)
  (7B, adaptive)
       │
       ▼
  Cost Tracker (System) ──▶ Circuit Breaker (loop)
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from config import settings
from core.graph.circuit_breaker import circuit_breaker_node
from core.graph.nodes import (
    build_node,
    code_reviewer_node,
    context_compressor_node,
    cost_tracker_node,
    developer_node,
    memory_recall_node,
    memory_saver_node,
    documentation_node,
    router_node,
    signing_node,
    spec_drafter_node,
    spec_reviewer_node,
    test_generator_node,
    test_runner_node,
    deployment_gen_node,
    evolution_node,
)
from core.graph.state import AntigravityState, Phase


# ─────────────────────────────────────────────
# Routing Functions
# ─────────────────────────────────────────────


def _route_after_circuit_breaker(state: AntigravityState) -> str:
    """Si el circuit breaker se disparó, ir a END. Si no, al router."""
    if state.get("circuit_breaker_tripped", False):
        return "end"
    return "router"


def _route_by_phase(state: AntigravityState) -> str:
    """Envía al nodo correcto basado en la fase decidida por el Router."""
    phase = state.get("phase", Phase.INIT.value)

    routing_map = {
        Phase.INIT.value: "spec_drafter",
        Phase.SPEC_DRAFTING.value: "spec_drafter",
        Phase.SPEC_REVIEW.value: "spec_reviewer",
        Phase.CODING.value: "developer",
        Phase.CODE_REVIEW.value: "code_reviewer",
        Phase.TESTING.value: "test_runner",
        Phase.BUILD.value: "builder",
        Phase.SIGNING.value: "signer",
        Phase.DOCUMENTATION.value: "documentation_node",
        Phase.TEST_GENERATION.value: "test_generator",
        Phase.DEPLOYMENT.value: "deployment_architect",
        Phase.EVOLUTION.value: "evolution_strategist",
        Phase.COMPLETE.value: "memory_saver",  # guardar en FAISS antes de END
        Phase.FAILED.value: "end",
    }

    return routing_map.get(phase, "end")


def _should_compress_context(state: AntigravityState) -> str:
    """
    Compresión adaptativa:
    1. Si los tokens del debate superan el threshold → comprimir
    2. Fallback: comprimir cada 2 ciclos
    3. Si no hay historial → saltar
    """
    debate_history = state.get("debate_history", [])

    # Sin historial: no hay nada que comprimir
    if not debate_history:
        return "cost_tracker"

    # Estimación de tokens (1 palabra ≈ 1.3 tokens)
    debate_tokens = sum(
        len(entry.get("summary", "").split()) * 1.3
        for entry in debate_history
    )

    if debate_tokens > settings.context_token_threshold:
        return "compressor"

    # Fallback: cada 2 ciclos
    cycle = state.get("cycle_count", 0)
    if cycle > 0 and cycle % 2 == 0:
        return "compressor"

    return "cost_tracker"


# ─────────────────────────────────────────────
# Graph Builder
# ─────────────────────────────────────────────


def build_graph() -> StateGraph:
    """
    Construye y retorna el StateGraph de Antigravity v0.1.

    No compila el grafo — eso se hace en main.py con el checkpointer.
    """
    graph = StateGraph(AntigravityState)

    # ── Agregar todos los nodos ──
    graph.add_node("circuit_breaker", circuit_breaker_node)
    graph.add_node("memory_recall", memory_recall_node)
    graph.add_node("router", router_node)
    graph.add_node("spec_drafter", spec_drafter_node)
    graph.add_node("spec_reviewer", spec_reviewer_node)
    graph.add_node("developer", developer_node)
    graph.add_node("code_reviewer", code_reviewer_node)
    graph.add_node("test_runner", test_runner_node)
    graph.add_node("builder", build_node)
    graph.add_node("signer", signing_node)
    graph.add_node("documentation_node", documentation_node)
    graph.add_node("test_generator", test_generator_node)
    graph.add_node("deployment_architect", deployment_gen_node)
    graph.add_node("evolution_strategist", evolution_node)
    graph.add_node("memory_saver", memory_saver_node)
    graph.add_node("compressor", context_compressor_node)
    graph.add_node("cost_tracker", cost_tracker_node)

    # ── Entry Point: memory_recall → circuit_breaker ──
    graph.set_entry_point("memory_recall")
    graph.add_edge("memory_recall", "circuit_breaker")

    # ── Circuit Breaker → Router o END ──
    graph.add_conditional_edges(
        "circuit_breaker",
        _route_after_circuit_breaker,
        {
            "end": END,
            "router": "router",
        },
    )

    # ── Router → Fase correspondiente ──
    graph.add_conditional_edges(
        "router",
        _route_by_phase,
        {
            "spec_drafter": "spec_drafter",
            "spec_reviewer": "spec_reviewer",
            "developer": "developer",
            "code_reviewer": "code_reviewer",
            "test_runner": "test_runner",
            "builder": "builder",
            "signer": "signer",
            "documentation_node": "documentation_node",
            "test_generator": "test_generator",
            "deployment_architect": "deployment_architect",
            "evolution_strategist": "evolution_strategist",
            "memory_saver": "memory_saver",
            "end": END,
        },
    )

    # memory_saver → END
    graph.add_edge("memory_saver", END)

    # ── Cada nodo de trabajo → ¿Comprimir? → Cost Tracker → Loop ──
    work_nodes = [
        "spec_drafter",
        "spec_reviewer",
        "developer",
        "code_reviewer",
        "test_runner",
        "builder",
        "signer",
        "documentation_node",
        "test_generator",
        "deployment_architect",
        "evolution_strategist",
    ]

    for node in work_nodes:
        graph.add_conditional_edges(
            node,
            _should_compress_context,
            {
                "compressor": "compressor",
                "cost_tracker": "cost_tracker",
            },
        )

    # Compressor → Cost Tracker
    graph.add_edge("compressor", "cost_tracker")

    # Cost Tracker → back to Circuit Breaker (main loop)
    graph.add_edge("cost_tracker", "circuit_breaker")

    return graph
