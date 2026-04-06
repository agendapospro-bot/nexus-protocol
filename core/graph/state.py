"""
antigravity/core/graph/state.py
Estado central del grafo de LangGraph.

Reglas de diseño:
  - Campos [ROUTER]: únicos que el modelo 7B recibe para decidir la fase.
  - Campos [AGENT]:  modelos pesados (70B) los procesan para generar código/spec.
  - Campos [SYSTEM]: escritos por nodos del sistema, nunca por LLMs.
"""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, TypedDict

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Enums — El Router 7B decide basándose en estos
# ─────────────────────────────────────────────


class Phase(str, Enum):
    """Fase actual del pipeline. [ROUTER]"""

    INIT = "init"
    SPEC_DRAFTING = "spec_drafting"
    SPEC_REVIEW = "spec_review"
    CODING = "coding"
    CODE_REVIEW = "code_review"
    TESTING = "testing"
    BUILD = "build"
    SIGNING = "signing"
    DOCUMENTATION = "documentation"
    TEST_GENERATION = "test_generation"
    DEPLOYMENT = "deployment"
    EVOLUTION = "evolution"
    COMPLETE = "complete"
    FAILED = "failed"


class ReviewVerdict(str, Enum):
    """Resultado de una revisión."""

    APPROVED = "approved"
    NEEDS_CHANGES = "needs_changes"
    REJECTED = "rejected"


class Severity(str, Enum):
    """Severidad de errores detectados."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ─────────────────────────────────────────────
# Pydantic Models — Datos ricos para agentes 70B
# ─────────────────────────────────────────────


class ComponentSpec(BaseModel):
    """Especificación de un componente/pantalla de la app."""

    name: str = Field(..., description="Nombre del componente, ej: 'LoginScreen'")
    description: str = Field(..., description="Qué hace este componente")
    type: str = Field(
        ...,
        description="activity | fragment | composable | service | viewmodel | repository",
    )
    dependencies: list[str] = Field(
        default_factory=list, description="Componentes de los que depende"
    )
    api_endpoints: list[str] = Field(
        default_factory=list, description="Endpoints que consume"
    )
    acceptance_criteria: list[str] = Field(
        default_factory=list, description="Criterios para que QA lo apruebe"
    )


class AppSpec(BaseModel):
    """Especificación completa de la aplicación. Contrato inmutable post-aprobación."""

    app_name: str
    package_name: str = Field(
        ..., pattern=r"^[a-z][a-z0-9]*(\.[a-z][a-z0-9]*)+$"
    )
    min_sdk: int = Field(default=26, ge=21, le=35)
    target_sdk: int = Field(default=34, ge=26, le=35)
    description: str
    features: list[str]
    components: list[ComponentSpec]
    data_model: dict[str, Any] = Field(
        default_factory=dict, description="Esquema de datos simplificado"
    )
    tech_stack: list[str] = Field(
        default_factory=lambda: ["Kotlin", "Jetpack Compose", "Room", "Hilt"]
    )
    permissions: list[str] = Field(
        default_factory=list,
        description="Android permissions requeridos (ej: INTERNET, CAMERA)",
    )


class CodeFile(BaseModel):
    """Un archivo de código generado."""

    path: str = Field(
        ...,
        description="Ruta relativa, ej: 'app/src/main/java/com/example/MainActivity.kt'",
    )
    content: str
    language: str = Field(default="kotlin")
    version: int = Field(default=1, description="Se incrementa en cada corrección")
    last_agent: str = Field(
        ..., description="ID del agente que lo generó/modificó"
    )


class ReviewComment(BaseModel):
    """Un comentario de revisión sobre un archivo."""

    file_path: str
    line_range: tuple[int, int] | None = None
    severity: Severity
    message: str
    suggested_fix: str | None = None


class DebateEntry(BaseModel):
    """Una entrada en el historial de debates."""

    round: int
    agent_id: str
    agent_role: str  # "developer" | "reviewer" | "architect"
    action: str  # "propose" | "critique" | "approve" | "reject"
    summary: str  # Resumen de la posición (NO el texto completo)
    artifacts_referenced: list[str] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)


class QAExecutionResult(BaseModel):
    """Resultado de ejecución real o análisis estático del QA node."""

    file_path: str
    execution_type: str  # "subprocess" | "static_analysis"
    passed: bool
    stdout: str = ""
    stderr: str = ""
    error_message: str | None = None
    execution_time_ms: int = 0


class TestResult(BaseModel):
    """Resultado de la ejecución de tests."""

    test_name: str
    passed: bool
    error_message: str | None = None
    execution_time_ms: int = 0
    stdout: str = ""
    stderr: str = ""


class BuildResult(BaseModel):
    """Resultado del build del APK."""

    success: bool
    apk_path: str | None = None
    apk_size_mb: float | None = None
    build_time_seconds: float = 0
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CostTracker(BaseModel):
    """
    Telemetría de consumo. El Circuit Breaker lee esto
    para decidir si frenar el sistema.
    """

    total_tokens_input: int = 0
    total_tokens_output: int = 0
    total_llm_calls: int = 0
    total_tool_calls: int = 0
    total_docker_executions: int = 0
    elapsed_seconds: float = 0
    phase_attempts: dict[str, int] = Field(
        default_factory=dict,
        description="Cuántas veces se ha intentado cada fase. Ej: {'coding': 3}",
    )

    def add_tokens(self, input_tokens: int, output_tokens: int) -> "CostTracker":
        """Retorna una copia con tokens sumados."""
        return self.model_copy(
            update={
                "total_tokens_input": self.total_tokens_input + input_tokens,
                "total_tokens_output": self.total_tokens_output + output_tokens,
                "total_llm_calls": self.total_llm_calls + 1,
            }
        )

    def record_phase_attempt(self, phase: str) -> "CostTracker":
        """Retorna una copia con el intento de fase registrado."""
        new_attempts = self.phase_attempts.copy()
        new_attempts[phase] = new_attempts.get(phase, 0) + 1
        return self.model_copy(update={"phase_attempts": new_attempts})

    @property
    def total_tokens(self) -> int:
        return self.total_tokens_input + self.total_tokens_output


# ─────────────────────────────────────────────
# Estado Principal — TypedDict para LangGraph
# ─────────────────────────────────────────────


class AntigravityState(TypedDict):
    """
    Estado central del grafo.

    Campos [ROUTER]:  el modelo 7B solo recibe estos para decidir.
    Campos [AGENT]:   modelos pesados (70B) los procesan.
    Campos [SYSTEM]:  escritos por nodos del sistema, no por LLMs.
    Campos [MCP]:     herramientas disponibles para la tarea.
    """

    # ═══ [ROUTER] — Campos para el modelo 7B ═══
    task_id: str
    phase: str                           # Phase enum value
    review_verdict: str | None           # ReviewVerdict enum value
    error_count: int
    max_errors_before_escalation: int
    cycle_count: int
    escalation_count: int
    is_spec_approved: bool
    is_build_successful: bool
    is_tests_passing: bool
    current_component_index: int           # Índice del componente actual en spec.components
    total_components: int                  # Total de componentes en la spec
    all_components_coded: bool             # True cuando todos los componentes están generados

    # ═══ [AGENT] — Campos ricos para modelos 70B ═══
    objective: str
    spec: dict | None                    # AppSpec serialized
    code_files: list[dict]               # list[CodeFile serialized]
    review_comments: list[dict]          # list[ReviewComment serialized]
    debate_history: list[dict]           # list[DebateEntry serialized]
    debate_summary: str
    test_results: list[dict]             # list[TestResult serialized]
    build_result: dict | None            # BuildResult serialized

    # ═══ [SYSTEM] — Solo escritos por nodos del sistema ═══
    cost: dict                           # CostTracker serialized
    circuit_breaker_tripped: bool
    circuit_breaker_reason: str
    created_at: float
    last_updated_at: float
    qa_execution_results: list[dict]     # list[QAExecutionResult serialized]
    detected_stack: str                  # "web" | "kotlin" | "python" | "unknown"

    # ═══ [MCP] — Tools disponibles ═══
    available_tools: list[str]
    tool_execution_log: list[dict]


def create_initial_state(objective: str) -> AntigravityState:
    """Factory function — crea un estado inicial limpio."""
    now = time.time()
    return AntigravityState(
        # ROUTER
        task_id=str(uuid.uuid4()),
        phase=Phase.INIT.value,
        review_verdict=None,
        error_count=0,
        max_errors_before_escalation=3,
        cycle_count=0,
        escalation_count=0,
        is_spec_approved=False,
        is_build_successful=False,
        is_tests_passing=False,
        current_component_index=0,
        total_components=0,
        all_components_coded=False,
        # AGENT
        objective=objective,
        spec=None,
        code_files=[],
        review_comments=[],
        debate_history=[],
        debate_summary="",
        test_results=[],
        build_result=None,
        # SYSTEM
        cost=CostTracker().model_dump(),
        circuit_breaker_tripped=False,
        circuit_breaker_reason="",
        created_at=now,
        last_updated_at=now,
        qa_execution_results=[],
        detected_stack="unknown",
        # MCP
        available_tools=[],
        tool_execution_log=[],
    )
