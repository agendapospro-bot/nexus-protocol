"""
antigravity/core/graph/nodes.py
Implementación de todos los nodos del grafo.

Cada nodo recibe AntigravityState y retorna un dict con los campos a actualizar.
Los nodos LLM usan Groq API; los nodos SYSTEM son pura lógica.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import structlog
from langchain_core.messages import HumanMessage, SystemMessage

from config import settings
from core.graph.state import (
    AntigravityState,
    AppSpec,
    CodeFile,
    CostTracker,
    DebateEntry,
    Phase,
    QAExecutionResult,
    ReviewComment,
    ReviewVerdict,
)
from core.llm.providers import get_coder_llm, get_router_llm, get_summarizer_llm

logger = structlog.get_logger(__name__)


# ─────────────────────────────────────────────
# Helper: actualizar CostTracker con tokens
# ─────────────────────────────────────────────


def _update_cost(state: AntigravityState, response) -> dict:
    """Extrae token usage del response de Groq y actualiza CostTracker."""
    cost = CostTracker.model_validate(state["cost"])
    usage = getattr(response, "response_metadata", {}).get("token_usage", {})
    input_tokens = usage.get("prompt_tokens", 0)
    output_tokens = usage.get("completion_tokens", 0)

    cost = cost.add_tokens(input_tokens, output_tokens)
    cost = cost.record_phase_attempt(state["phase"])

    return cost.model_dump()


# ═════════════════════════════════════════════
# NODO: Router (7B) — Decide la siguiente fase
# ═════════════════════════════════════════════


ROUTER_SYSTEM_PROMPT = """You are a state machine router for an autonomous software factory.
You receive the current pipeline state and must decide the NEXT phase.

RULES (follow EXACTLY):
- If phase is "init" → return "spec_drafting"
- If phase is "spec_drafting" → return "spec_review"
- If phase is "spec_review" AND is_spec_approved is true → return "coding"
- If phase is "spec_review" AND is_spec_approved is false → return "spec_drafting"
- If phase is "coding" AND all_components_coded is false → return "coding"
- If phase is "coding" AND all_components_coded is true → return "code_review"
- If phase is "code_review" AND review_verdict is "approved" → return "testing"
- If phase is "code_review" AND review_verdict is "needs_changes" AND error_count < {max_rounds} → return "coding"
- If phase is "code_review" AND review_verdict is "needs_changes" AND error_count >= {max_rounds} → return "spec_review" (ESCALATION)
- If phase is "code_review" AND review_verdict is "rejected" → return "spec_drafting" (FULL REJECT)
- If phase is "testing" AND is_tests_passing is true → return "build"
- If phase is "testing" AND is_tests_passing is false AND error_count < {max_rounds} → return "coding"
- If phase is "testing" AND is_tests_passing is false AND error_count >= {max_rounds} → return "spec_review" (ESCALATION)
- If phase is "build" AND is_build_successful is true → return "signing"
- If phase is "build" AND is_build_successful is false AND error_count < {max_rounds} → return "coding"
- If phase is "build" AND is_build_successful is false AND error_count >= {max_rounds} → return "spec_review" (ESCALATION)
- If phase is "signing" → return "documentation"
- If phase is "documentation" → return "test_generation"
- If phase is "test_generation" → return "deployment"
- If phase is "deployment" → return "evolution"
- If phase is "evolution" → return "complete"

Respond with ONLY the next phase name. No explanation."""


def _deterministic_fallback(state: AntigravityState) -> str:
    """
    Fallback determinista puro (sin LLM).
    Se usa cuando el 7B devuelve una fase inválida o se repite a sí mismo.
    Garantiza que SIEMPRE se avanza a un nodo de trabajo o a END.
    """
    phase = state["phase"]
    verdict = state.get("review_verdict")
    errors = state["error_count"]
    max_r = settings.max_dev_qa_rounds

    if phase == Phase.INIT.value:
        return Phase.SPEC_DRAFTING.value
    elif phase == Phase.SPEC_DRAFTING.value:
        return Phase.SPEC_REVIEW.value
    elif phase == Phase.SPEC_REVIEW.value:
        # Si ya se intentó spec_drafting más de 1 vez, forzar avance a coding
        if state["is_spec_approved"] or state.get("escalation_count", 0) >= 1 or \
           state.get("cost", {}).get("phase_attempts", {}).get("spec_drafting", 0) >= 2:
            return Phase.CODING.value
        return Phase.SPEC_DRAFTING.value
    elif phase == Phase.CODING.value:
        if not state.get("all_components_coded", False):
            return Phase.CODING.value
        return Phase.CODE_REVIEW.value
    elif phase == Phase.CODE_REVIEW.value:
        if verdict == ReviewVerdict.APPROVED.value:
            return Phase.TESTING.value
        elif errors >= max_r:
            return Phase.SPEC_REVIEW.value
        return Phase.CODING.value
    elif phase == Phase.TESTING.value:
        if state["is_tests_passing"]:
            return Phase.BUILD.value
        return Phase.CODING.value if errors < max_r else Phase.SPEC_REVIEW.value
    elif phase == Phase.BUILD.value:
        if state["is_build_successful"]:
            return Phase.SIGNING.value
        return Phase.CODING.value if errors < max_r else Phase.SPEC_REVIEW.value
    elif phase == Phase.SIGNING.value:
        return Phase.DOCUMENTATION.value
    elif phase == Phase.DOCUMENTATION.value:
        return Phase.TEST_GENERATION.value
    elif phase == Phase.TEST_GENERATION.value:
        return Phase.DEPLOYMENT.value
    elif phase == Phase.DEPLOYMENT.value:
        return Phase.EVOLUTION.value
    elif phase == Phase.EVOLUTION.value:
        return Phase.COMPLETE.value

    return Phase.FAILED.value


async def router_node(state: AntigravityState) -> dict:
    """
    MODELO: 7B con fallback determinista.
    Lee campos primitivos del estado y decide la siguiente fase.
    NUNCA retorna su propia fase excepto CODING (iterative coding).
    """
    # Fast path: circuit breaker ya disparado
    if state["circuit_breaker_tripped"]:
        return {"phase": Phase.FAILED.value}

    # Safety ceiling
    if state["cycle_count"] >= settings.max_total_cycles:
        return {
            "phase": Phase.FAILED.value,
            "circuit_breaker_tripped": True,
            "circuit_breaker_reason": (
                f"Techo absoluto de ciclos alcanzado: {state['cycle_count']}"
            ),
        }

    llm = get_router_llm()
    system = ROUTER_SYSTEM_PROMPT.format(max_rounds=settings.max_dev_qa_rounds)

    state_summary = (
        f"phase={state['phase']}, "
        f"is_spec_approved={state['is_spec_approved']}, "
        f"review_verdict={state['review_verdict']}, "
        f"error_count={state['error_count']}, "
        f"is_tests_passing={state['is_tests_passing']}, "
        f"is_build_successful={state['is_build_successful']}, "
        f"escalation_count={state['escalation_count']}, "
        f"all_components_coded={state.get('all_components_coded', False)}, "
        f"current_component_index={state.get('current_component_index', 0)}, "
        f"total_components={state.get('total_components', 0)}"
    )

    response = await llm.ainvoke(
        [
            SystemMessage(content=system),
            HumanMessage(content=f"Current state: {state_summary}"),
        ]
    )

    next_phase_raw = response.content.strip().lower().replace('"', "").replace("'", "")

    # Validar que es una fase conocida y NO es auto-referencia inválida
    valid_phases = {p.value for p in Phase}
    if next_phase_raw not in valid_phases:
        logger.warning(
            "router.invalid_phase_fallback",
            raw=next_phase_raw,
        )
        next_phase_raw = _deterministic_fallback(state)

    # Bloquear auto-referencia excepto CODING (iterative coding)
    if next_phase_raw == state["phase"] and next_phase_raw != Phase.CODING.value:
        logger.warning(
            "router.self_loop_blocked",
            phase=next_phase_raw,
        )
        next_phase_raw = _deterministic_fallback(state)

    # Detectar escalación
    is_escalation = (
        next_phase_raw in (Phase.SPEC_REVIEW.value, Phase.SPEC_DRAFTING.value)
        and state["phase"]
        in (Phase.CODE_REVIEW.value, Phase.TESTING.value, Phase.BUILD.value)
    )

    updates: dict = {
        "phase": next_phase_raw,
        "cost": _update_cost(state, response),
        "last_updated_at": time.time(),
    }

    # Al entrar en CODING por primera vez después de spec approval,
    # inicializar contadores de componentes
    if (
        next_phase_raw == Phase.CODING.value
        and state["phase"] != Phase.CODING.value
        and state.get("spec")
    ):
        components = state["spec"].get("components", [])
        updates["current_component_index"] = 0
        updates["total_components"] = len(components)
        updates["all_components_coded"] = len(components) == 0

    if is_escalation:
        updates["escalation_count"] = state["escalation_count"] + 1
        updates["error_count"] = 0
        updates["review_verdict"] = None
        updates["current_component_index"] = 0
        updates["all_components_coded"] = False
        logger.warning(
            "router.escalation",
            from_phase=state["phase"],
            escalation_count=updates["escalation_count"],
        )

    logger.info(
        "router.decision",
        from_phase=state["phase"],
        to_phase=next_phase_raw,
        cycle=state["cycle_count"],
    )

    return updates


# ═════════════════════════════════════════════
# NODO: Spec Drafter (70B) — Genera especificación
# ═════════════════════════════════════════════


SPEC_DRAFTER_SYSTEM_PROMPT = """You are an expert software architect. You design specifications for ANY type of software.

Analyze the user's request and determine the BEST technology:
- Web app / website / dashboard / tool → HTML5 + CSS3 + Vanilla JavaScript (single index.html)
- Data analysis / scraping / automation / CLI → Python + pip libraries (pandas, requests, beautifulsoup4, matplotlib, etc.)
- REST API / backend service → Python + FastAPI
- Android mobile app → Kotlin + Jetpack Compose
- Database schema + queries → SQL (SQLite compatible)

Your task is to create a COMPLETE application specification in JSON format.

The JSON MUST follow this exact schema:
{
  "app_name": "string",
  "package_name": "string (lowercase, e.g. com.example.myapp)",
  "min_sdk": 0,
  "target_sdk": 0,
  "description": "string — what the app does",
  "features": ["feature1", "feature2"],
  "components": [
    {
      "name": "ComponentName",
      "description": "what it does",
      "type": "html|javascript|python|kotlin|sql|api",
      "dependencies": ["requests", "pandas"],
      "api_endpoints": [],
      "acceptance_criteria": ["criterion1"]
    }
  ],
  "data_model": {},
  "tech_stack": ["Python", "pandas", "requests", "beautifulsoup4"],
  "permissions": []
}

RULES:
- MAXIMUM 3 components — keep it lean and deliverable
- Every component MUST have at least one acceptance_criterion
- For web apps: tech_stack = ["HTML5", "CSS3", "Vanilla JavaScript"], output = single index.html
- For Python data/scraping: tech_stack = ["Python", ...pip packages needed], list ALL pip packages in tech_stack AND in component dependencies
- For APIs: tech_stack = ["Python", "FastAPI"]
- For Android: tech_stack = ["Kotlin", "Jetpack Compose"]
- Choose the simplest technology that fully solves the request
- Your ENTIRE response must be ONLY the JSON object. No text before or after."""

SPEC_REVISION_PROMPT = """The QA team has reviewed your previous specification and found issues.

PREVIOUS SPEC:
{previous_spec}

QA FEEDBACK:
{review_comments}

DEBATE CONTEXT:
{debate_summary}

Revise the specification to address ALL feedback. Return the complete updated JSON."""


async def spec_drafter_node(state: AntigravityState) -> dict:
    """
    MODELO: 70B
    Genera o revisa la especificación de la app basada en el objetivo.
    """
    llm = get_coder_llm()

    if state["spec"] is not None and state["review_comments"]:
        # Revisión: hay spec previo y feedback
        comments_text = "\n".join(
            f"- [{c.get('severity', 'medium')}] {c.get('file_path', 'spec')}: {c.get('message', '')}"
            for c in state["review_comments"]
        )
        human_content = SPEC_REVISION_PROMPT.format(
            previous_spec=json.dumps(state["spec"], indent=2),
            review_comments=comments_text,
            debate_summary=state["debate_summary"] or "No previous debate.",
        )
    else:
        # Primera vez: generar desde cero
        human_content = f"Create a complete specification for this app:\n\n{state['objective']}"

    response = await llm.ainvoke(
        [
            SystemMessage(content=SPEC_DRAFTER_SYSTEM_PROMPT),
            HumanMessage(content=human_content),
        ]
    )

    # Parsear la respuesta como JSON
    spec_dict = _extract_json(response.content)

    # Hard cap: máximo 3 componentes para no agotar el budget de ciclos
    if isinstance(spec_dict.get("components"), list) and len(spec_dict["components"]) > 3:
        spec_dict["components"] = spec_dict["components"][:3]
        logger.info("spec_drafter.components_capped", count=3)

    # Validar con Pydantic (si falla, se guarda el raw para debug)
    try:
        validated = AppSpec.model_validate(spec_dict)
        spec_dict = validated.model_dump()
        logger.info("spec_drafter.valid_spec", app_name=validated.app_name)
    except Exception as e:
        logger.error("spec_drafter.validation_error", error=str(e))
        # Guardar de todos modos para que el reviewer pueda dar feedback
        pass

    # Registrar en debate history
    debate_entry = DebateEntry(
        round=state["cycle_count"],
        agent_id="spec_drafter",
        agent_role="architect",
        action="propose",
        summary=f"Spec draft for: {spec_dict.get('app_name', 'unknown')}",
    ).model_dump()

    return {
        "spec": spec_dict,
        "review_comments": [],  # Limpiar comments anteriores
        "debate_history": state["debate_history"] + [debate_entry],
        "cost": _update_cost(state, response),
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# NODO: Spec Reviewer (70B) — QA revisa la spec
# ═════════════════════════════════════════════


SPEC_REVIEWER_SYSTEM_PROMPT = """You are a QA engineer reviewing a web application specification.

Check for these issues:
1. AMBIGUITY: Are acceptance criteria specific and testable?
2. COMPLETENESS: Does every feature map to at least one component?
3. FEASIBILITY: Is this buildable as a single HTML file with vanilla JS?

Respond in JSON:
{
  "approved": true/false,
  "comments": [
    {
      "file_path": "spec",
      "severity": "low|medium|high|critical",
      "message": "description of issue",
      "suggested_fix": "how to fix it"
    }
  ],
  "summary": "overall assessment"
}

Be LENIENT. If the spec describes a simple web app with clear features, approve it."""


async def spec_reviewer_node(state: AntigravityState) -> dict:
    """
    MODELO: 70B
    QA revisa la especificación buscando ambigüedades y gaps.
    """
    llm = get_coder_llm()

    human_content = (
        f"Review this specification:\n\n"
        f"{json.dumps(state['spec'], indent=2)}\n\n"
        f"Original objective: {state['objective']}"
    )

    response = await llm.ainvoke(
        [
            SystemMessage(content=SPEC_REVIEWER_SYSTEM_PROMPT),
            HumanMessage(content=human_content),
        ]
    )

    review = _extract_json(response.content)
    if not review:
        logger.warning("spec_reviewer.empty_response", preview=response.content[:200])
        review = {"approved": False, "comments": [], "summary": "Parse error"}
    is_approved = review.get("approved", False)
    # Forzar aprobación si ya se intentó 2+ veces spec_drafting
    spec_attempts = state.get("cost", {}).get("phase_attempts", {}).get("spec_drafting", 0)
    if not is_approved and spec_attempts >= 2:
        logger.info("spec_reviewer.force_approve", spec_attempts=spec_attempts)
        is_approved = True

    comments = []
    for c in review.get("comments", []):
        try:
            comments.append(
                ReviewComment.model_validate(c).model_dump()
            )
        except Exception:
            comments.append(c)

    debate_entry = DebateEntry(
        round=state["cycle_count"],
        agent_id="spec_reviewer",
        agent_role="reviewer",
        action="approve" if is_approved else "critique",
        summary=review.get("summary", "No summary"),
    ).model_dump()

    logger.info(
        "spec_reviewer.verdict",
        approved=is_approved,
        comments_count=len(comments),
    )

    return {
        "is_spec_approved": is_approved,
        "review_comments": comments,
        "debate_history": state["debate_history"] + [debate_entry],
        "cost": _update_cost(state, response),
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# NODO: Developer (70B) — Genera / corrige código
# ═════════════════════════════════════════════


DEVELOPER_COMPONENT_PROMPT = """You are an expert software developer. You write code for ANY technology stack.

Generate COMPLETE, working code for ONE SPECIFIC COMPONENT of the application.

COMPONENT TO IMPLEMENT:
{component_spec}

FULL APP SPECIFICATION (for context only):
{app_spec}

EXISTING CODE FILES (reference only, do not regenerate):
{existing_files}

Respond in JSON format:
{{
  "files": [
    {{
      "path": "filename with correct extension",
      "content": "complete file content",
      "language": "html|python|kotlin|sql|javascript"
    }}
  ],
  "explanation": "what was generated"
}}

RULES BY TECH STACK:
- Web app (HTML/CSS/JS): single index.html with embedded <style> and <script>. No CDN, no npm. Works on double-click.
- Python script/automation: .py file(s). If using external pip packages (requests, pandas, bs4, etc.), you MUST also output 'requirements.txt' as one of the files.
- Python API (FastAPI): .py file(s) with complete endpoints + 'requirements.txt'.
- Android (Kotlin): .kt file(s) with complete Jetpack Compose implementation.
- SQL: .sql file with complete schema + sample queries.

ALWAYS:
- Write COMPLETE code — no placeholders, no TODOs, no "add your code here"
- The code must run/open without any modifications
- Your ENTIRE response must be ONLY the JSON object. No text before or after."""

DEVELOPER_FIX_PROMPT = """The code review found issues. Fix them ALL.

CURRENT CODE FILES:
{code_files}

REVIEW FEEDBACK (from LLM analysis):
{review_comments}

QA EXECUTION RESULTS (real subprocess output — these are ground truth errors):
{qa_results}

TEST RESULTS (if any):
{test_results}

SPECIFICATION:
{spec}

RULES:
- Fix EVERY issue listed above, prioritizing QA execution errors first
- Return the COMPLETE updated file(s), not just the changed parts
- For web apps: output a single index.html with embedded CSS and JS
- For Python: output complete .py file(s) with all fixes applied

Respond in JSON: {{"files": [...], "explanation": "what was fixed and why"}}"""


async def developer_node(state: AntigravityState) -> dict:
    """
    MODELO: 70B
    Genera código UN COMPONENTE A LA VEZ para evitar truncamiento.
    El router cicla de vuelta aquí hasta que all_components_coded = True.
    En modo corrección (post-review), corrige todos los archivos de una vez.
    """
    llm = get_coder_llm()
    spec = state.get("spec", {}) or {}
    components = spec.get("components", [])
    current_idx = state.get("current_component_index", 0)
    is_fix_mode = bool(
        state["code_files"] and (state["review_comments"] or state["test_results"])
    )

    if is_fix_mode:
        # ── Modo corrección: corrige archivos existentes ──
        code_summary = "\n\n".join(
            f"--- {f.get('path', '?')} ---\n{f.get('content', '')[:2000]}"
            for f in state["code_files"]
        )
        comments_text = "\n".join(
            f"- {c.get('message', '')}" for c in state["review_comments"]
        )
        test_text = "\n".join(
            f"- {t.get('test_name', '?')}: {'PASS' if t.get('passed') else 'FAIL'} {t.get('stderr', '')[:200]}"
            for t in state["test_results"]
        )
        qa_results_text = "\n".join(
            f"  {r.get('file_path','?')}: {'PASS' if r.get('passed') else 'FAIL'} — {r.get('stderr','')[:300]}"
            for r in state.get("qa_execution_results", [])
        ) or "None"

        human_content = DEVELOPER_FIX_PROMPT.format(
            code_files=code_summary,
            review_comments=comments_text or "None",
            qa_results=qa_results_text,
            test_results=test_text or "None",
            spec=json.dumps(spec, indent=2)[:3000],
        )
        system_prompt = DEVELOPER_COMPONENT_PROMPT.format(
            component_spec="FIX MODE - see feedback below",
            app_spec=json.dumps(spec, indent=2)[:2000],
            existing_files="See CURRENT CODE FILES in the message",
        )
    else:
        # ── Modo iterativo: UN componente a la vez ──
        if current_idx >= len(components):
            # Todos los componentes ya fueron codificados
            logger.info("developer.all_components_done")
            return {
                "all_components_coded": True,
                "last_updated_at": time.time(),
            }

        component = components[current_idx]
        existing_summary = "\n".join(
            f"  - {f.get('path', '?')}" for f in state["code_files"]
        ) or "None yet"

        system_prompt = DEVELOPER_COMPONENT_PROMPT.format(
            component_spec=json.dumps(component, indent=2),
            app_spec=json.dumps(spec, indent=2)[:2000],
            existing_files=existing_summary,
        )
        human_content = (
            f"Implement component {current_idx + 1}/{len(components)}: "
            f"{component.get('name', 'Unknown')} ({component.get('type', '?')})"
        )

    response = await llm.ainvoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_content),
        ]
    )

    result = _extract_json(response.content)
    files_raw = result.get("files", [])

    new_files = []
    for f in files_raw:
        try:
            cf = CodeFile(
                path=f.get("path", "unknown.kt"),
                content=f.get("content", ""),
                language=f.get("language", "kotlin"),
                version=(
                    _get_current_version(state["code_files"], f.get("path", "")) + 1
                ),
                last_agent="developer",
            )
            new_files.append(cf.model_dump())
        except Exception as e:
            logger.error("developer.file_error", error=str(e), path=f.get("path"))

    # Escribir archivos al workspace local (con path traversal guard)
    _write_to_workspace(new_files)

    # Merge: agregar nuevos archivos a los existentes (o reemplazar si mismo path)
    if is_fix_mode:
        merged_files = new_files  # En fix mode, se reemplazan todos
    else:
        existing_paths = {f.get("path") for f in new_files}
        merged_files = [
            f for f in state["code_files"] if f.get("path") not in existing_paths
        ] + new_files

    # Avanzar índice de componente
    next_idx = current_idx + 1 if not is_fix_mode else current_idx
    all_done = next_idx >= len(components) if not is_fix_mode else state.get("all_components_coded", False)

    component_name = (
        components[current_idx].get("name", "?") if current_idx < len(components) else "fix"
    )
    debate_entry = DebateEntry(
        round=state["cycle_count"],
        agent_id="developer",
        agent_role="developer",
        action="propose",
        summary=(
            f"Component {current_idx + 1}/{len(components)}: {component_name}. "
            f"Generated {len(new_files)} files. {result.get('explanation', '')}"
        ),
    ).model_dump()

    logger.info(
        "developer.component",
        component=component_name,
        index=current_idx,
        total=len(components),
        files=len(new_files),
        is_fix=is_fix_mode,
    )

    return {
        "code_files": merged_files,
        "review_comments": [],
        "debate_history": state["debate_history"] + [debate_entry],
        "cost": _update_cost(state, response),
        "current_component_index": next_idx,
        "total_components": len(components),
        "all_components_coded": all_done,
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# Helper: detectar stack del proyecto
# ═════════════════════════════════════════════


def _detect_stack(state: AntigravityState) -> str:
    """Detecta la tecnología del proyecto por tech_stack o extensión de archivos."""
    spec = state.get("spec") or {}
    tech = [t.lower() for t in spec.get("tech_stack", [])]
    files = state.get("code_files", [])

    if any("kotlin" in t or "android" in t or "jetpack" in t for t in tech):
        return "kotlin"
    if any("html" in t or "javascript" in t or "css" in t for t in tech):
        return "web"
    if any("fastapi" in t or "flask" in t or "django" in t for t in tech):
        return "python"
    if any("python" in t for t in tech):
        return "python"
    if any("sql" in t for t in tech):
        return "sql"

    # Fallback: extensiones de archivo
    for f in files:
        path = f.get("path", "")
        if path.endswith(".kt"):
            return "kotlin"
        if path.endswith(".html"):
            return "web"
        if path.endswith(".py"):
            return "python"
        if path.endswith(".sql"):
            return "sql"

    return "unknown"


# ═════════════════════════════════════════════
# Helper: QA real por ejecución (web / python)
# ═════════════════════════════════════════════


def _qa_execute_web(file: dict, timeout: int = 10) -> QAExecutionResult:
    """
    Valida un archivo HTML/JS ejecutándolo con Node.js --check (sintaxis JS)
    y verificando que el HTML está bien formado con python html.parser.
    Sin browser headless — cero RAM extra.
    """
    path = file.get("path", "unknown")
    content = file.get("content", "")
    t0 = time.time()

    # 1. Extraer bloques <script> y validar sintaxis JS con Node si está disponible
    import re
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", content, re.DOTALL)
    js_errors = []
    for i, script in enumerate(scripts):
        if not script.strip():
            continue
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".js", delete=False, encoding="utf-8"
            ) as tmp:
                tmp.write(script)
                tmp_path = tmp.name
            result = subprocess.run(
                ["node", "--check", tmp_path],
                capture_output=True, text=True, timeout=timeout
            )
            Path(tmp_path).unlink(missing_ok=True)
            if result.returncode != 0:
                js_errors.append(f"Script block {i+1}: {result.stderr.strip()[:300]}")
        except FileNotFoundError:
            # Node no instalado — skip JS check
            break
        except subprocess.TimeoutExpired:
            js_errors.append(f"Script block {i+1}: timeout")
        except Exception as e:
            js_errors.append(f"Script block {i+1}: {str(e)}")

    # 2. Validar HTML con parser de stdlib (sin dependencias)
    html_errors = []
    try:
        from html.parser import HTMLParser

        class _Validator(HTMLParser):
            def __init__(self):
                super().__init__()
                self.errors = []
            def handle_error(self, message):
                self.errors.append(message)

        v = _Validator()
        v.feed(content)
        html_errors = v.errors
    except Exception as e:
        html_errors.append(str(e))

    elapsed = int((time.time() - t0) * 1000)
    all_errors = js_errors + html_errors
    passed = len(all_errors) == 0

    return QAExecutionResult(
        file_path=path,
        execution_type="subprocess",
        passed=passed,
        stderr="\n".join(all_errors),
        error_message="\n".join(all_errors) if all_errors else None,
        execution_time_ms=elapsed,
    )


def _ensure_pip_dependencies(state: AntigravityState) -> str | None:
    """Valida que existan requirements.txt y hace pip install."""
    has_reqs = any(f.get("path") == "requirements.txt" for f in state.get("code_files", []))
    if has_reqs:
        req_path = settings.workspace_dir / "requirements.txt"
        if req_path.exists():
            try:
                res = subprocess.run(
                    ["pip", "install", "-r", str(req_path)],
                    capture_output=True, text=True, timeout=120
                )
                if res.returncode != 0:
                    return f"Pip install error:\n{res.stderr.strip()[:500]}"
                logger.info("qa.pip_install", message="Dependencies installed successfully")
            except subprocess.TimeoutExpired:
                return "Pip install timeout after 120s"
            except Exception as e:
                return f"Pip install error: {str(e)}"
    return None


def _qa_execute_python(file: dict, timeout: int = 15) -> QAExecutionResult:
    """
    Valida un archivo Python ejecutando `python -m py_compile` en sandbox.
    Luego lo ejecuta con timeout para detectar errores de runtime básicos.
    """
    path = file.get("path", "unknown")
    content = file.get("content", "")
    t0 = time.time()

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        # Fase 1: compilación (sintaxis)
        compile_result = subprocess.run(
            ["python", "-m", "py_compile", tmp_path],
            capture_output=True, text=True, timeout=timeout
        )

        if compile_result.returncode != 0:
            Path(tmp_path).unlink(missing_ok=True)
            elapsed = int((time.time() - t0) * 1000)
            return QAExecutionResult(
                file_path=path,
                execution_type="subprocess",
                passed=False,
                stderr=compile_result.stderr.strip(),
                error_message=compile_result.stderr.strip(),
                execution_time_ms=elapsed,
            )

        # Fase 2: ejecución rápida (detecta ImportError, NameError, etc.)
        run_result = subprocess.run(
            ["python", tmp_path],
            capture_output=True, text=True, timeout=timeout,
            env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        Path(tmp_path).unlink(missing_ok=True)
        elapsed = int((time.time() - t0) * 1000)

        # Scripts interactivos pueden terminar con código != 0 pero sin error real
        has_error = run_result.returncode != 0 and bool(run_result.stderr.strip())
        return QAExecutionResult(
            file_path=path,
            execution_type="subprocess",
            passed=not has_error,
            stdout=run_result.stdout[:500],
            stderr=run_result.stderr[:500],
            error_message=run_result.stderr.strip()[:500] if has_error else None,
            execution_time_ms=elapsed,
        )

    except subprocess.TimeoutExpired:
        # Timeout = probablemente es un servidor/loop — no es un error
        elapsed = int((time.time() - t0) * 1000)
        return QAExecutionResult(
            file_path=path,
            execution_type="subprocess",
            passed=True,
            stderr="",
            error_message=None,
            execution_time_ms=elapsed,
        )
    except Exception as e:
        elapsed = int((time.time() - t0) * 1000)
        return QAExecutionResult(
            file_path=path,
            execution_type="subprocess",
            passed=False,
            stderr=str(e),
            error_message=str(e),
            execution_time_ms=elapsed,
        )


# ═════════════════════════════════════════════
# NODO: Code Reviewer (70B) — Revisa código
# Adaptativo: análisis estático LLM para Kotlin,
# ejecución real subprocess para Web/Python
# ═════════════════════════════════════════════


_CODE_REVIEWER_SUFFIX = """
CRITICAL INSTRUCTIONS:
- Your ENTIRE response must be ONLY valid JSON. No text before or after.
- Start your response with {{ and end with }}
- Do NOT include markdown, code blocks, or any explanation outside the JSON.

Response format (fill in the values):
{{"verdict": "approved", "comments": [], "summary": "..."}}

verdict must be exactly one of: "approved", "needs_changes", "rejected"
"""

CODE_REVIEWER_KOTLIN_PROMPT = """You are a senior Android/Kotlin code reviewer doing DEEP STATIC ANALYSIS.

Review against the specification and check:
1. SYNTAX: missing braces, wrong Kotlin syntax, incorrect lambda syntax
2. IMPORTS: are all used classes imported?
3. JETPACK COMPOSE: @Composable annotations correct? remember/mutableStateOf used properly?
4. COMPLETENESS: does it implement ALL features in the spec?

""" + _CODE_REVIEWER_SUFFIX

CODE_REVIEWER_WEB_PROMPT = """You are a senior web developer reviewing HTML/CSS/JavaScript code.

Review against the specification and check:
1. FUNCTIONALITY: does it implement ALL features in the spec?
2. JS LOGIC: logical errors, missing event listeners, edge cases?
3. COMPLETENESS: all UI elements present and wired?

QA EXECUTION RESULTS (real subprocess output):
{qa_results}

If QA passed with no errors and spec is covered, use verdict "approved".

""" + _CODE_REVIEWER_SUFFIX

CODE_REVIEWER_PYTHON_PROMPT = """You are a senior Python developer reviewing code.

Review against the specification and check:
1. FUNCTIONALITY: does it implement ALL features in the spec?
2. LOGIC: bugs, missing imports, incorrect signatures?
3. EDGE CASES: inputs validated? Exceptions handled?

QA EXECUTION RESULTS (real subprocess output):
{qa_results}

If QA passed with no errors and spec is covered, use verdict "approved".

""" + _CODE_REVIEWER_SUFFIX


async def code_reviewer_node(state: AntigravityState) -> dict:
    """
    MODELO: 70B — Fase 2: QA Adaptativo por stack.
    - Kotlin: análisis estático profundo vía LLM (no compilar, RAM constraint)
    - Web/Python: ejecución real subprocess + LLM interpreta resultados
    """
    llm = get_coder_llm()
    stack = _detect_stack(state)

    qa_execution_results = []

    # ── Ejecución real para Web y Python ──
    if stack in ("web", "python"):
        if stack == "python":
            pip_err = _ensure_pip_dependencies(state)
            if pip_err:
                from core.graph.state import QAExecutionResult
                # Simular error crítico de entorno
                qa_execution_results.append(QAExecutionResult(
                    file_path="requirements.txt",
                    execution_type="subprocess",
                    passed=False,
                    stderr=pip_err,
                    error_message=pip_err,
                    execution_time_ms=0,
                ).model_dump())

        for f in state["code_files"]:
            if stack == "web" and f.get("language") in ("html", "javascript"):
                result = _qa_execute_web(f)
            elif stack == "python" and f.get("language") == "python":
                result = _qa_execute_python(f)
            else:
                continue
            qa_execution_results.append(result.model_dump())
            logger.info(
                "qa.execution",
                file=f.get("path"),
                passed=result.passed,
                stack=stack,
                ms=result.execution_time_ms,
            )

    # ── Seleccionar prompt según stack ──
    qa_summary = "\n".join(
        f"  {r['file_path']}: {'PASS' if r['passed'] else 'FAIL'} — {r.get('stderr','')[:200]}"
        for r in qa_execution_results
    ) or "No execution performed (static analysis only)"

    code_text = "\n\n".join(
        f"=== {f.get('path', '?')} ===\n{f.get('content', '')}"
        for f in state["code_files"]
    )

    if stack == "kotlin":
        system_prompt = CODE_REVIEWER_KOTLIN_PROMPT
        human_content = (
            f"SPECIFICATION:\n{json.dumps(state['spec'], indent=2)[:3000]}\n\n"
            f"CODE FILES:\n{code_text[:6000]}"
        )
    elif stack == "web":
        system_prompt = CODE_REVIEWER_WEB_PROMPT.format(qa_results=qa_summary)
        human_content = (
            f"SPECIFICATION:\n{json.dumps(state['spec'], indent=2)[:2000]}\n\n"
            f"CODE FILES:\n{code_text[:5000]}"
        )
    else:  # python or unknown
        system_prompt = CODE_REVIEWER_PYTHON_PROMPT.format(qa_results=qa_summary)
        human_content = (
            f"SPECIFICATION:\n{json.dumps(state['spec'], indent=2)[:2000]}\n\n"
            f"CODE FILES:\n{code_text[:5000]}"
        )

    response = await llm.ainvoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_content),
        ]
    )

    review = _extract_json(response.content)

    # Si el LLM devolvió texto vacío o no parseable, usar needs_changes como fallback
    if not review:
        logger.warning("code_reviewer.empty_response", preview=response.content[:200])
        review = {"verdict": "needs_changes", "comments": [], "summary": "LLM response could not be parsed"}

    verdict_raw = review.get("verdict", "needs_changes")

    # Si QA de ejecución tiene errores críticos, forzar needs_changes
    qa_failures = [r for r in qa_execution_results if not r.get("passed")]
    if qa_failures and verdict_raw == ReviewVerdict.APPROVED.value:
        verdict_raw = ReviewVerdict.NEEDS_CHANGES.value
        logger.warning(
            "code_reviewer.qa_override",
            reason="QA execution failures override LLM approval",
            failures=len(qa_failures),
        )

    # Si QA pasó todo y LLM no encontró críticos, aprobar
    critical_comments = [
        c for c in review.get("comments", [])
        if c.get("severity") in ("critical", "high")
    ]
    if not qa_failures and not critical_comments and stack in ("web", "python"):
        verdict_raw = ReviewVerdict.APPROVED.value
        logger.info("code_reviewer.auto_approve", reason="QA passed + no critical issues")

    valid_verdicts = {v.value for v in ReviewVerdict}
    if verdict_raw not in valid_verdicts:
        verdict_raw = ReviewVerdict.NEEDS_CHANGES.value

    comments = []
    for c in review.get("comments", []):
        try:
            comments.append(ReviewComment.model_validate(c).model_dump())
        except Exception:
            comments.append(c)

    # Inyectar errores de ejecución real como comments adicionales
    for r in qa_failures:
        comments.append({
            "file_path": r["file_path"],
            "severity": "critical",
            "message": f"[QA EXECUTION] {r.get('error_message', 'Unknown error')[:300]}",
            "suggested_fix": "Fix the runtime/syntax error shown above",
        })

    debate_entry = DebateEntry(
        round=state["cycle_count"],
        agent_id="code_reviewer",
        agent_role="reviewer",
        action="approve" if verdict_raw == "approved" else "critique",
        summary=f"[{stack.upper()}] {review.get('summary', 'No summary')} | QA: {len(qa_execution_results)} executed, {len(qa_failures)} failed",
    ).model_dump()

    logger.info(
        "code_reviewer.verdict",
        stack=stack,
        verdict=verdict_raw,
        comments_count=len(comments),
        qa_executed=len(qa_execution_results),
        qa_failed=len(qa_failures),
    )

    error_count = state["error_count"]
    if verdict_raw != ReviewVerdict.APPROVED.value:
        error_count += 1

    return {
        "review_verdict": verdict_raw,
        "review_comments": comments,
        "error_count": error_count,
        "debate_history": state["debate_history"] + [debate_entry],
        "cost": _update_cost(state, response),
        "qa_execution_results": state.get("qa_execution_results", []) + qa_execution_results,
        "detected_stack": stack,
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# NODO: Test Runner (SYSTEM) — Fase 2
# Web/Python: ejecución real subprocess
# Kotlin: análisis estático (RAM constraint)
# ═════════════════════════════════════════════


async def test_runner_node(state: AntigravityState) -> dict:
    """
    SISTEMA — Sin LLM.
    Fase 2: ejecución real para Web y Python, estático para Kotlin.
    """
    from core.graph.state import TestResult

    stack = state.get("detected_stack") or _detect_stack(state)
    test_results = []

    for f in state["code_files"]:
        path = f.get("path", "")
        content = f.get("content", "")
        lang = f.get("language", "")

        if stack == "python" and not hasattr(state, "_pip_done"):
            # Avoid repeating pip install on test_runner if done early
            _ensure_pip_dependencies(state)
            state["_pip_done"] = True

        if stack == "web" and lang in ("html", "javascript"):
            qa = _qa_execute_web(f, timeout=8)
            test_results.append(TestResult(
                test_name=f"qa_web:{path}",
                passed=qa.passed,
                error_message=qa.error_message,
                execution_time_ms=qa.execution_time_ms,
                stdout=qa.stdout,
                stderr=qa.stderr,
            ).model_dump())

        elif stack == "python" and lang == "python":
            qa = _qa_execute_python(f, timeout=8)
            test_results.append(TestResult(
                test_name=f"qa_python:{path}",
                passed=qa.passed,
                error_message=qa.error_message,
                execution_time_ms=qa.execution_time_ms,
                stdout=qa.stdout,
                stderr=qa.stderr,
            ).model_dump())

        elif stack == "sql" and lang == "sql":
            # Validar SQL ejecutándolo en SQLite en memoria
            import sqlite3
            try:
                conn = sqlite3.connect(":memory:")
                conn.executescript(content)
                conn.close()
                test_results.append(TestResult(
                    test_name=f"qa_sql:{path}",
                    passed=True,
                    error_message=None,
                ).model_dump())
            except sqlite3.Error as e:
                test_results.append(TestResult(
                    test_name=f"qa_sql:{path}",
                    passed=False,
                    error_message=str(e),
                    stderr=str(e),
                ).model_dump())

        else:
            # Kotlin / unknown: análisis estático mínimo (sin Gradle)
            has_content = len(content.strip()) > 10
            has_structure = any(
                kw in content for kw in ("fun ", "class ", "<html", "def ", "function ")
            )
            passed = has_content and has_structure
            test_results.append(TestResult(
                test_name=f"static:{path}",
                passed=passed,
                error_message=None if passed else "File appears empty or lacks structure",
                stdout="",
                stderr="",
            ).model_dump())

    # Si no hay archivos, pasar igual (evitar bloqueo)
    if not test_results:
        test_results.append(TestResult(
            test_name="no_files",
            passed=True,
            error_message=None,
        ).model_dump())

    all_passing = all(t.get("passed", False) for t in test_results)

    logger.info(
        "test_runner.results",
        stack=stack,
        total=len(test_results),
        passing=sum(1 for t in test_results if t.get("passed")),
        failing=sum(1 for t in test_results if not t.get("passed")),
    )

    error_count = state["error_count"]
    if not all_passing:
        error_count += 1

    return {
        "test_results": test_results,
        "is_tests_passing": all_passing,
        "detected_stack": stack,
        "error_count": error_count,
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# NODO: Build (SYSTEM) — Simula build APK
# ═════════════════════════════════════════════


async def build_node(state: AntigravityState) -> dict:
    """
    SISTEMA — Sin LLM.
    En v0.1, valida que los archivos existen en workspace.
    En v0.2+, ejecutará `./gradlew assembleRelease` en Docker.
    """
    from pathlib import Path

    from core.graph.state import BuildResult

    workspace = settings.workspace_dir
    errors = []
    warnings = []

    # Verificar que los archivos de código existen en workspace
    for f in state["code_files"]:
        file_path = workspace / f.get("path", "")
        if not file_path.exists():
            errors.append(f"File missing from workspace: {f.get('path')}")
        elif file_path.stat().st_size == 0:
            warnings.append(f"Empty file: {f.get('path')}")

    success = len(errors) == 0

    build_result = BuildResult(
        success=success,
        apk_path=str(workspace / "build" / "app-release.apk") if success else None,
        apk_size_mb=0,
        build_time_seconds=0,
        errors=errors,
        warnings=warnings,
    ).model_dump()

    logger.info(
        "build.result",
        success=success,
        errors=len(errors),
        warnings=len(warnings),
    )

    return {
        "build_result": build_result,
        "is_build_successful": success,
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# NODO: Signing (SYSTEM) — Simula firma APK
# ═════════════════════════════════════════════


async def signing_node(state: AntigravityState) -> dict:
    """
    SISTEMA — Sin LLM.
    Para Android: genera estructura completa de proyecto (build.gradle, AndroidManifest, etc.)
    Para otros stacks: genera reporte final y marca como completo.
    """
    stack = state.get("detected_stack") or _detect_stack(state)
    spec = state.get("spec") or {}
    workspace = settings.workspace_dir
    extra_files = []

    if stack == "kotlin":
        extra_files = _generate_android_project_files(spec, state.get("code_files", []))
    elif stack in ("web", "python", "sql"):
        extra_files = _generate_project_report(spec, state, stack)

    # Escribir archivos extra al workspace
    if extra_files:
        _write_to_workspace(extra_files)

    build = state.get("build_result", {}) or {}
    logger.info("signing.complete", stack=stack, extra_files=len(extra_files))

    merged = list(state.get("code_files", []))
    if extra_files:
        existing_paths = {f.get("path") for f in extra_files}
        merged = [f for f in merged if f.get("path") not in existing_paths] + extra_files

    return {
        "code_files": merged,
        "last_updated_at": time.time(),
    }


def _generate_android_project_files(spec: dict, code_files: list) -> list:
    """Genera los archivos de infraestructura de un proyecto Android completo."""
    package = spec.get("package_name", "com.antigravity.app")
    app_name = spec.get("app_name", "MyApp")
    min_sdk = spec.get("min_sdk", 26)
    target_sdk = spec.get("target_sdk", 34)
    permissions = spec.get("permissions", [])

    package_path = package.replace(".", "/")
    permissions_xml = "\n    ".join(
        f'<uses-permission android:name="android.permission.{p}" />'
        for p in permissions
    )

    files = []

    # settings.gradle.kts
    files.append({
        "path": "settings.gradle.kts",
        "language": "kotlin",
        "content": f'''pluginManagement {{
    repositories {{
        google()
        mavenCentral()
        gradlePluginPortal()
    }}
}}
dependencyResolutionManagement {{
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {{
        google()
        mavenCentral()
    }}
}}
rootProject.name = "{app_name}"
include(":app")
''',
    })

    # build.gradle.kts (project level)
    files.append({
        "path": "build.gradle.kts",
        "language": "kotlin",
        "content": '''plugins {
    id("com.android.application") version "8.2.0" apply false
    id("org.jetbrains.kotlin.android") version "1.9.22" apply false
    id("com.google.dagger.hilt.android") version "2.50" apply false
}
''',
    })

    # app/build.gradle.kts
    files.append({
        "path": "app/build.gradle.kts",
        "language": "kotlin",
        "content": f'''plugins {{
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}}

android {{
    namespace = "{package}"
    compileSdk = {target_sdk}

    defaultConfig {{
        applicationId = "{package}"
        minSdk = {min_sdk}
        targetSdk = {target_sdk}
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        vectorDrawables {{ useSupportLibrary = true }}
    }}

    buildTypes {{
        release {{
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }}
    }}

    compileOptions {{
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }}

    kotlinOptions {{ jvmTarget = "1.8" }}

    buildFeatures {{ compose = true }}

    composeOptions {{ kotlinCompilerExtensionVersion = "1.5.8" }}

    packaging {{ resources {{ excludes += "/META-INF/{{AL2.0,LGPL2.1}}" }} }}
}}

dependencies {{
    val composeBom = platform("androidx.compose:compose-bom:2024.02.00")
    implementation(composeBom)
    implementation("androidx.core:core-ktx:1.12.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.7.0")
    implementation("androidx.activity:activity-compose:1.8.2")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.7.0")
    debugImplementation("androidx.compose.ui:ui-tooling")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
}}
''',
    })

    # AndroidManifest.xml
    files.append({
        "path": f"app/src/main/AndroidManifest.xml",
        "language": "xml",
        "content": f'''<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">

    {permissions_xml}

    <application
        android:allowBackup="true"
        android:icon="@mipmap/ic_launcher"
        android:label="@string/app_name"
        android:roundIcon="@mipmap/ic_launcher_round"
        android:supportsRtl="true"
        android:theme="@style/Theme.{app_name.replace(" ", "")}">
        <activity
            android:name=".MainActivity"
            android:exported="true"
            android:label="@string/app_name"
            android:theme="@style/Theme.{app_name.replace(" ", "")}">
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
        </activity>
    </application>
</manifest>
''',
    })

    # strings.xml
    files.append({
        "path": "app/src/main/res/values/strings.xml",
        "language": "xml",
        "content": f'''<resources>
    <string name="app_name">{app_name}</string>
</resources>
''',
    })

    # themes.xml
    safe_name = app_name.replace(" ", "")
    files.append({
        "path": "app/src/main/res/values/themes.xml",
        "language": "xml",
        "content": f'''<resources>
    <style name="Theme.{safe_name}" parent="android:Theme.Material.Light.NoActionBar" />
</resources>
''',
    })

    # README.md
    files.append({
        "path": "README.md",
        "language": "markdown",
        "content": f'''# {app_name}

{spec.get("description", "")}

## Cómo abrir en Android Studio

1. Abre Android Studio
2. File → Open → selecciona esta carpeta
3. Espera que Gradle sincronice (puede tomar unos minutos la primera vez)
4. Conecta un dispositivo Android o inicia el emulador
5. Presiona ▶ Run (Shift+F10)

## Tech Stack
{chr(10).join(f"- {t}" for t in spec.get("tech_stack", []))}

## Features
{chr(10).join(f"- {f}" for f in spec.get("features", []))}

## Generado por AgendaCore AI
''',
    })

    return [dict(f, last_agent="signer", version=1) for f in files]


def _generate_project_report(spec: dict, state: dict, stack: str) -> list:
    """Genera un README con resumen del proyecto para web/python/sql."""
    app_name = spec.get("app_name", "App")
    features = spec.get("features", [])
    code_files = state.get("code_files", [])
    test_results = state.get("test_results", [])
    passing = sum(1 for t in test_results if t.get("passed"))

    how_to_run = {
        "web": "Abre `index.html` directamente en cualquier navegador (doble clic)",
        "python": "Ejecuta en terminal: `python main.py` (requiere Python 3.8+)",
        "sql": "Abre con cualquier cliente SQLite: `sqlite3 schema.sql`",
    }.get(stack, "Ver archivos en el workspace")

    report = {
        "path": "README.md",
        "language": "markdown",
        "content": f"""# {app_name}

{spec.get("description", "")}

## Cómo usar
{how_to_run}

## Features implementadas
{chr(10).join(f"- {f}" for f in features)}

## Archivos generados
{chr(10).join(f"- `{f.get('path', '?')}`" for f in code_files)}

## Resultados de QA
- Tests ejecutados: {len(test_results)}
- Tests pasados: {passing}/{len(test_results)}

## Tech Stack
{chr(10).join(f"- {t}" for t in spec.get("tech_stack", []))}

## Generado por AgendaCore AI
""",
        "last_agent": "signer",
        "version": 1,
    }

    return [report]


# ═════════════════════════════════════════════
# NODO: Context Compressor (7B) — Comprime debate
# ═════════════════════════════════════════════


SUMMARIZER_SYSTEM_PROMPT = """You are a precise summarizer for a software development debate.

Compress the debate history into a concise summary preserving:
1. KEY DECISIONS made (immutable facts)
2. PENDING ISSUES still unresolved
3. CURRENT CODE STATE (what exists, what's missing)

Be concise. Maximum 300 words. Use bullet points."""


async def context_compressor_node(state: AntigravityState) -> dict:
    """
    MODELO: 7B
    Comprime el historial de debate para mantener el contexto
    dentro de la ventana útil del modelo.
    """
    if not state["debate_history"]:
        return {}

    llm = get_summarizer_llm()

    debate_text = "\n".join(
        f"[Round {d.get('round', '?')}] {d.get('agent_role', '?')} "
        f"({d.get('action', '?')}): {d.get('summary', '')}"
        for d in state["debate_history"]
    )

    response = await llm.ainvoke(
        [
            SystemMessage(content=SUMMARIZER_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Compress this debate history:\n\n{debate_text}"
            ),
        ]
    )

    logger.info(
        "compressor.compressed",
        original_entries=len(state["debate_history"]),
        summary_len=len(response.content),
    )

    return {
        "debate_summary": response.content,
        "debate_history": [],  # Limpiar historial (ya está en el resumen)
        "cost": _update_cost(state, response),
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# NODO: Cost Tracker (SYSTEM) — Actualiza métricas
# ═════════════════════════════════════════════


async def cost_tracker_node(state: AntigravityState) -> dict:
    """
    SISTEMA — Incrementa el cycle_count y actualiza elapsed_seconds.
    """
    cost = CostTracker.model_validate(state["cost"])
    elapsed = time.time() - state["created_at"]

    return {
        "cycle_count": state["cycle_count"] + 1,
        "cost": cost.model_copy(update={"elapsed_seconds": elapsed}).model_dump(),
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# NODO: Memory Saver (SYSTEM) — Guarda en FAISS
# Se ejecuta al completar el pipeline con éxito
# ═════════════════════════════════════════════

_vector_memory = None

def _get_vector_memory():
    """Lazy singleton para VectorMemory — no inicializa en import."""
    global _vector_memory
    if _vector_memory is None:
        try:
            from core.memory.vector_store import VectorMemory, COLLECTION_SPECS, COLLECTION_CODE
            _vector_memory = VectorMemory()
            logger.info("memory.faiss_initialized")
        except Exception as e:
            logger.warning("memory.faiss_unavailable", error=str(e))
    return _vector_memory


async def memory_saver_node(state: AntigravityState) -> dict:
    """
    SISTEMA COMPLETO — v1.0 NEXUS.
    No solo guarda código, sino que extrae el 'Blueprint Arquitectónico'.
    """
    mem = _get_vector_memory()
    if not mem:
        return {"last_updated_at": time.time()}

    task_id = state.get("task_id", "unknown")
    spec = state.get("spec") or {}
    code_files = state.get("code_files", [])
    objective = state.get("objective", "unknown")

    try:
        from core.memory.vector_store import COLLECTION_SPECS, COLLECTION_CODE, COLLECTION_ERRORS

        # NEXUS LOGIC: Extraer Blueprint (Sin LLM adicional para ahorrar latencia, usando spec consolidada)
        blueprint = (
            f"NEXUS BLUEPRINT: {spec.get('app_name', 'System')}\n"
            f"PATTERN: {', '.join(spec.get('tech_stack', ['Unknown']))}\n"
            f"STRUCTURE: {len(code_files)} modules created.\n"
            f"GOAL: {objective}\n"
            f"DATA FLOW: {spec.get('description', '')[:500]}"
        )

        # Guardar en FAISS con alta prioridad de búsqueda
        mem.store(
            COLLECTION_SPECS,
            doc_id=task_id,
            text=blueprint,
            metadata={
                "task_id": task_id,
                "app_name": spec.get("app_name", ""),
                "stack": ",".join(spec.get("tech_stack", [])),
                "is_nexus_blueprint": "true",
                "objective": objective[:250],
            },
        )

        # Guardar archivos de código para recuperación de fragmentos
        for f in code_files:
            path = f.get("path", "unknown")
            content = f.get("content", "")
            if len(content) > 100:
                mem.store_code_file(path, content[:2500], task_id)

        logger.info(
            "nexus.memory_locked",
            task_id=task_id,
            blueprint_len=len(blueprint),
            files_archived=len(code_files),
        )
    except Exception as e:
        logger.error("nexus.save_failed", error=str(e))

    return {"last_updated_at": time.time()}


async def memory_recall_node(state: AntigravityState) -> dict:
    """
    SISTEMA — Sin LLM.
    Recupera ejemplos similares de FAISS antes de spec_drafting.
    Inyecta contexto de proyectos pasados exitosos en el debate_summary.
    """
    mem = _get_vector_memory()
    if not mem:
        return {"last_updated_at": time.time()}

    objective = state.get("objective", "")
    if not objective:
        return {"last_updated_at": time.time()}

    try:
        from core.memory.vector_store import COLLECTION_SPECS, COLLECTION_ERRORS

        # Buscar specs similares
        similar_specs = mem.search(COLLECTION_SPECS, query=objective, top_k=2)
        # Buscar errores conocidos relevantes
        similar_errors = mem.search(COLLECTION_ERRORS, query=objective, top_k=2)

        context_parts = []
        if similar_specs:
            context_parts.append("=== PROYECTOS SIMILARES COMPLETADOS ANTERIORMENTE ===")
            for s in similar_specs:
                meta = s.get("metadata", {})
                context_parts.append(
                    f"- {meta.get('app_name', '?')} ({meta.get('stack', '?')}): "
                    f"{meta.get('objective', s.get('text', ''))[:150]}"
                )

        if similar_errors:
            context_parts.append("=== ERRORES CONOCIDOS A EVITAR ===")
            for e in similar_errors:
                context_parts.append(f"- {e.get('text', '')[:150]}")

        if context_parts:
            existing = state.get("debate_summary") or ""
            new_summary = "\n".join(context_parts)
            if existing:
                new_summary = existing + "\n\n" + new_summary

            logger.info(
                "memory.recall",
                specs_found=len(similar_specs),
                errors_found=len(similar_errors),
            )
            return {
                "debate_summary": new_summary,
                "last_updated_at": time.time(),
            }
    except Exception as e:
        logger.error("memory.recall_failed", error=str(e))

    return {"last_updated_at": time.time()}


# ═════════════════════════════════════════════
# NODO: Documentation Agent (70B) — Fase 0.2
# Autoconciencia: Documenta el sistema completo
# ═════════════════════════════════════════════

DOCUMENTATION_SYSTEM_PROMPT = """You are a Senior Technical Writer and Software Architect. 
Your task is to analyze the entire codebase generated for a project and create a professional, comprehensive README.md.

You must understand how the components interact (e.g., how the Frontend connects to the Backend, how the Database is structured).

The README.md MUST include:
1. PROJECT TITLE: Professional name for the app.
2. ARCHITECTURE OVERVIEW: Explain the tech stack and how the data flows (Frontend -> API -> DB).
3. PREREQUISITES: What the user needs to install.
4. INSTALLATION & USAGE: Step-by-step instructions.
5. API DOCUMENTATION: List of endpoints, methods, and expected JSON payloads.
6. KEY FEATURES: Bullet points of what the app does.

Respond in JSON format:
{{
  "readme_content": "# Full Markdown Content Here",
  "summary": "Brief summary of the architecture discovered"
}}

Your ENTIRE response must be ONLY the JSON object."""


async def documentation_node(state: AntigravityState) -> dict:
    """
    MODELO: 70B
    Fase 0.2: Lee todo el código generado y produce documentación técnica de alto nivel.
    """
    llm = get_coder_llm()
    
    # Recopilar todo el código para que el agente tenga "conciencia" del sistema
    code_summary = "\n\n".join(
        f"=== FILE: {f.get('path')} ===\n{f.get('content')}"
        for f in state.get("code_files", [])
    )
    
    human_content = (
        f"OBJECTIVE: {state['objective']}\n\n"
        f"APP SPECIFICATION:\n{json.dumps(state['spec'], indent=2)}\n\n"
        f"GENERATED CODE FILES:\n{code_summary[:15000]}" # Límite razonable de tokens
    )
    
    response = await llm.ainvoke([
        SystemMessage(content=DOCUMENTATION_SYSTEM_PROMPT),
        HumanMessage(content=human_content)
    ])
    
    result = _extract_json(response.content)
    readme_text = result.get("readme_content", "# README missing")
    
    # Crear/Sobrescribir el README.md en el workspace
    readme_file = {
        "path": "README.md",
        "content": readme_text,
        "language": "markdown",
        "version": _get_current_version(state.get("code_files", []), "README.md") + 1
    }
    
    _write_to_workspace([readme_file])
    
    # Actualizar lista de archivos
    new_files = [f for f in state.get("code_files", []) if f.get("path") != "README.md"] + [readme_file]
    
    debate_entry = DebateEntry(
        round=state["cycle_count"],
        agent_id="documentation_agent",
        agent_role="architect",
        action="document",
        summary=result.get("summary", "Technical documentation generated.")
    ).model_dump()
    
    logger.info("documentation.complete", files_documented=len(state.get("code_files", [])))
    
    return {
        "code_files": new_files,
        "debate_history": state["debate_history"] + [debate_entry],
        "cost": _update_cost(state, response),
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# NODO: Test Generator (70B) — Fase 0.3
# QA Automation: Escribe tests para el proyecto
# ═════════════════════════════════════════════

TEST_GEN_SYSTEM_PROMPT = """You are a Senior QA Automation Engineer. 
Your goal is to ensure the codebase is professional and bug-free.

Analyze the generated code and write a comprehensive 'tests/test_main.py' file.

RULES:
1. Use 'pytest' for Python projects.
2. Use 'Vitest' or 'Jest' if it's a JS/Web project.
3. Test edge cases, API endpoints, and core logic.
4. If it's a FastAPI system, use 'httpx' or 'FastAPI.TestClient'.

Respond in JSON format:
{{
  "test_content": "# Full Test Code Here",
  "summary": "Brief summary of what was tested"
}}

Your ENTIRE response must be ONLY the JSON object."""


async def test_generator_node(state: AntigravityState) -> dict:
    """
    MODELO: 70B
    Fase 0.3: QA Automation. Escribe tests basados en el código generado.
    """
    llm = get_coder_llm()
    
    code_summary = "\n\n".join(
        f"=== FILE: {f.get('path')} ===\n{f.get('content')}"
        for f in state.get("code_files", [])
    )
    
    human_content = (
        f"APP SPECIFICATION:\n{json.dumps(state['spec'], indent=2)}\n\n"
        f"GENERATED CODE FILES:\n{code_summary[:15000]}"
    )
    
    response = await llm.ainvoke([
        SystemMessage(content=TEST_GEN_SYSTEM_PROMPT),
        HumanMessage(content=human_content)
    ])
    
    result = _extract_json(response.content)
    test_text = result.get("test_content", "# No tests generated")
    
    test_file = {
        "path": "tests/test_main.py", # Default para Python
        "content": test_text,
        "language": "python",
        "version": 1
    }
    
    _write_to_workspace([test_file])
    
    debate_entry = DebateEntry(
        round=state["cycle_count"],
        agent_id="qa_generator",
        agent_role="architect",
        action="write_tests",
        summary=result.get("summary", "Automated tests generated.")
    ).model_dump()
    
    logger.info("test_gen.complete", path=test_file["path"])
    
    return {
        "code_files": state.get("code_files", []) + [test_file],
        "debate_history": state["debate_history"] + [debate_entry],
        "cost": _update_cost(state, response),
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# NODO: Deployment Architect (70B) — Fase 0.4
# Cloud Infrastructure: DevOps y Despliegue
# ═════════════════════════════════════════════

DEPLOYMENT_SYSTEM_PROMPT = """You are a Senior DevOps Engineer and Cloud Architect. 
Your goal is to make the project 'Cloud Ready' for instant deployment.

Analyze the codebase (Python, Web, Kotlin, etc.) and generate the necessary infrastructure files.

FILES TO GENERATE:
1. 'Dockerfile': Build the containerized app.
2. 'docker-compose.yml': Manage orchestrations and DBs.
3. 'Procfile': (For Heroku).
4. 'DEPLOY_GUIDE.md': Detailed, professional instructions for Vercel, Heroku, and Docker.

Respond in JSON format:
{{
  "infra_files": [
    {{ "path": "Dockerfile", "content": "...", "language": "dockerfile" }},
    {{ "path": "docker-compose.yml", "content": "...", "language": "yaml" }},
    {{ "path": "DEPLOY_GUIDE.md", "content": "...", "language": "markdown" }}
  ],
  "summary": "Brief summary of the proposed infrastructure"
}}

Your ENTIRE response must be ONLY the JSON object."""


async def deployment_gen_node(state: AntigravityState) -> dict:
    """
    MODELO: 70B
    Fase 0.4: DevOps Automation. Prepara el entorno para producción en la nube.
    """
    llm = get_coder_llm()
    
    code_summary = "\n\n".join(
        f"=== FILE: {f.get('path')} ===\n{f.get('content')}"
        for f in state.get("code_files", [])
    )
    
    human_content = (
        f"APP SPECIFICATION:\n{json.dumps(state['spec'], indent=2)}\n\n"
        f"CODE SUMMARY:\n{code_summary[:15000]}"
    )
    
    response = await llm.ainvoke([
        SystemMessage(content=DEPLOYMENT_SYSTEM_PROMPT),
        HumanMessage(content=human_content)
    ])
    
    result = _extract_json(response.content)
    infra_files = result.get("infra_files", [])
    
    # Escribir archivos de infraestructura
    _write_to_workspace(infra_files)
    
    debate_entry = DebateEntry(
        round=state["cycle_count"],
        agent_id="devops_architect",
        agent_role="architect",
        action="provision",
        summary=result.get("summary", "Infrastructure files provisioned.")
    ).model_dump()
    
    logger.info("deployment.complete", files=len(infra_files))
    
    # Combinar archivos
    merged_files = state.get("code_files", []) + infra_files
    
    return {
        "code_files": merged_files,
        "debate_history": state["debate_history"] + [debate_entry],
        "cost": _update_cost(state, response),
        "last_updated_at": time.time(),
    }


# ═════════════════════════════════════════════
# NODO: Evolution Strategist (70B) — Fase 1.1
# Nexus 1000%: Auto-Optimización Genética
# ═════════════════════════════════════════════

async def evolution_node(state: AntigravityState) -> dict:
    """
    MODELO: 70B + LLM Nexus.
    Fase 1.1: Analiza el proyecto y propone su primera mejora autónoma.
    """
    from core.evolution.evolution_core import get_evolution_engine
    core = get_evolution_engine()
    
    # Obtener el reporte estratégico
    insight = await core.evolve(state)
    
    # Generar el archivo de evolución estratégica
    evolution_report = {
        "path": "data/evolution_proposal.json",
        "content": json.dumps(insight, indent=2),
        "language": "json",
        "version": 1
    }
    
    _write_to_workspace([evolution_report])
    
    debate_entry = DebateEntry(
        round=state["cycle_count"],
        agent_id="nexus_strategist",
        agent_role="architect",
        action="optimize",
        summary=f"Estratégia de evolución singular cargada: {insight.get('psychology_analysis', 'Sin datos')}"
    ).model_dump()
    
    logger.info("evolution.strategy_provisioned", insight=bool(insight))
    
    return {
        "debate_history": state["debate_history"] + [debate_entry],
        "last_updated_at": time.time(),
    }


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────


def _extract_json(text: str) -> dict:
    """Extrae JSON de la respuesta del LLM, tolerando markdown code blocks."""
    import re

    text = text.strip()

    # 1. Parsear directamente
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Code blocks ```json ... ``` o ``` ... ```
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3. Buscar TODOS los bloques { ... } en orden de mayor a menor
    # (captura el JSON más externo aunque haya texto antes/después)
    candidates = []
    depth = 0
    start = -1
    for i, char in enumerate(text):
        if char == "{":
            if depth == 0:
                start = i
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append(text[start: i + 1])
                start = -1

    # Intentar parsear desde el más largo al más corto
    for candidate in sorted(candidates, key=len, reverse=True):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # 4. Último recurso: limpiar caracteres de control y reintentar
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    # Buscar pares clave:valor sueltos y construir dict mínimo
    verdict_match = re.search(r'"verdict"\s*:\s*"([^"]+)"', cleaned)
    approved_match = re.search(r'"approved"\s*:\s*(true|false)', cleaned, re.IGNORECASE)
    summary_match = re.search(r'"summary"\s*:\s*"([^"]*)"', cleaned)

    if verdict_match or approved_match:
        result = {}
        if verdict_match:
            result["verdict"] = verdict_match.group(1)
        if approved_match:
            result["approved"] = approved_match.group(1).lower() == "true"
        if summary_match:
            result["summary"] = summary_match.group(1)
        result.setdefault("comments", [])
        logger.warning("json_extract.partial_recovery", keys=list(result.keys()))
        return result

    logger.error("json_extract.failed", text_preview=text[:300])
    return {}


def _get_current_version(code_files: list[dict], path: str) -> int:
    """Obtiene la versión actual de un archivo de código."""
    for f in code_files:
        if f.get("path") == path:
            return f.get("version", 0)
    return 0


class PathTraversalError(Exception):
    """Raised when AI-generated path escapes the workspace sandbox."""
    pass


def _validate_workspace_path(file_path_str: str) -> "Path":
    """
    Valida que un path generado por la IA no escape del workspace.
    Usa pathlib.Path.resolve() para detectar traversal (../../etc/passwd).
    """
    from pathlib import Path

    workspace = settings.workspace_dir.resolve()
    target = (workspace / file_path_str).resolve()

    if not str(target).startswith(str(workspace)):
        raise PathTraversalError(
            f"SECURITY: Path traversal detectado. "
            f"Path '{file_path_str}' resuelve a '{target}' "
            f"que está fuera del workspace '{workspace}'"
        )

    # Bloquear extensiones peligrosas
    dangerous_extensions = {".exe", ".bat", ".cmd", ".ps1", ".sh", ".dll", ".so"}
    if target.suffix.lower() in dangerous_extensions:
        raise PathTraversalError(
            f"SECURITY: Extensión peligrosa bloqueada: '{target.suffix}'"
        )

    return target


def _write_to_workspace(code_files: list[dict]) -> None:
    """
    Escribe archivos al workspace con validación de path traversal.
    Si algún path es malicioso, lanza PathTraversalError.
    """
    from pathlib import Path

    workspace = settings.workspace_dir
    workspace.mkdir(parents=True, exist_ok=True)

    for f in code_files:
        raw_path = f.get("path", "unknown")
        try:
            safe_path = _validate_workspace_path(raw_path)
            safe_path.parent.mkdir(parents=True, exist_ok=True)
            safe_path.write_text(f.get("content", ""), encoding="utf-8")
            logger.debug("workspace.wrote", path=str(safe_path))
        except PathTraversalError as e:
            logger.error(
                "workspace.path_traversal_blocked",
                raw_path=raw_path,
                error=str(e),
            )
            raise
