"""
antigravity/core/graph/circuit_breaker.py
Nodo independiente del grafo que se ejecuta ANTES del Router en cada iteración.
Evalúa 4 reglas de corte. Si alguna se dispara, el grafo se detiene.
"""

from __future__ import annotations

import time

import structlog

from config import settings
from core.graph.state import AntigravityState, CostTracker

logger = structlog.get_logger(__name__)


async def circuit_breaker_node(state: AntigravityState) -> dict:
    """
    SISTEMA (pura lógica, sin LLM).

    Se ejecuta ANTES de cada decisión del Router.
    Si detecta una condición de fallo, setea circuit_breaker_tripped = True
    y el Router redirige directamente a FAILED.

    Reglas:
      1. Token budget excedido        (> MAX_TOTAL_TOKENS)
      2. Timeout global               (> MAX_ELAPSED_SECONDS)
      3. Phase exhaustion              (una fase intentada demasiadas veces)
      4. Docker executions excesivas   (> MAX_DOCKER_EXECUTIONS)
    """
    cost = CostTracker.model_validate(state["cost"])

    # ── Regla 1: Token budget ──
    if cost.total_tokens > settings.max_total_tokens:
        reason = (
            f"Token budget excedido: {cost.total_tokens:,} / "
            f"{settings.max_total_tokens:,}"
        )
        logger.error("circuit_breaker.tripped", rule="token_budget", reason=reason)
        return {
            "circuit_breaker_tripped": True,
            "circuit_breaker_reason": reason,
        }

    # ── Regla 2: Timeout global ──
    elapsed = time.time() - state["created_at"]
    if elapsed > settings.max_elapsed_seconds:
        reason = (
            f"Timeout global: {elapsed / 60:.0f} min / "
            f"{settings.max_elapsed_seconds / 60:.0f} min"
        )
        logger.error("circuit_breaker.tripped", rule="timeout", reason=reason)
        return {
            "circuit_breaker_tripped": True,
            "circuit_breaker_reason": reason,
        }

    # ── Regla 3: Phase exhaustion ──
    max_phase_attempts = (
        settings.max_dev_qa_rounds * settings.max_architect_escalations
    )
    for phase_name, attempts in cost.phase_attempts.items():
        if attempts > max_phase_attempts:
            reason = (
                f"Fase '{phase_name}' intentada {attempts} veces "
                f"(máx: {max_phase_attempts})"
            )
            logger.error(
                "circuit_breaker.tripped", rule="phase_exhaustion", reason=reason
            )
            return {
                "circuit_breaker_tripped": True,
                "circuit_breaker_reason": reason,
            }

    # ── Regla 4: Docker runaway ──
    if cost.total_docker_executions > settings.max_docker_executions:
        reason = (
            f"Docker executions: {cost.total_docker_executions} / "
            f"{settings.max_docker_executions}"
        )
        logger.error("circuit_breaker.tripped", rule="docker_runaway", reason=reason)
        return {
            "circuit_breaker_tripped": True,
            "circuit_breaker_reason": reason,
        }

    # ── Todo OK ──
    logger.debug(
        "circuit_breaker.ok",
        tokens=cost.total_tokens,
        elapsed_min=f"{elapsed / 60:.1f}",
        cycles=state["cycle_count"],
    )
    return {}
