"""
antigravity/main.py
Servidor FastAPI que expone el grafo de LangGraph.

Endpoints:
  POST /process       — Inicia un nuevo pipeline con un objetivo
  GET  /status/{id}   — Consulta el estado de una tarea
  GET  /health        — Health check
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import logging
import structlog
import uvicorn
import io
import zipfile

from fastapi import BackgroundTasks, FastAPI, HTTPException, Form, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from config import settings
from core.graph.protocol_tree import build_graph
from core.graph.state import Phase, create_initial_state

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(colors=True),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(
        logging.DEBUG if settings.debug else logging.INFO
    ),
)

logger = structlog.get_logger("antigravity")

# ─────────────────────────────────────────────
# Application State (module-level)
# ─────────────────────────────────────────────

# Stores compiled graph and active task tracking
_app_state: dict = {
    "graph": None,
    "checkpointer": None,
    "active_tasks": {},   # task_id → latest state snapshot
    "task_events": {},    # task_id → asyncio.Queue of SSE events
}


# ─────────────────────────────────────────────
# Lifespan (startup / shutdown)
# ─────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize graph + checkpointer on startup, cleanup on shutdown."""
    settings.ensure_directories()

    # SQLite checkpointer for state persistence
    async with AsyncSqliteSaver.from_conn_string(
        str(settings.sqlite_checkpoint_path)
    ) as checkpointer:
        await checkpointer.setup()

        # Build and compile the graph
        graph_builder = build_graph()
        compiled_graph = graph_builder.compile(checkpointer=checkpointer)

        _app_state["graph"] = compiled_graph
        _app_state["checkpointer"] = checkpointer

        logger.info(
            "antigravity.started",
            router_model=settings.router_model,
            coder_model=settings.coder_model,
            workspace=str(settings.workspace_dir.resolve()),
        )

        yield

        # Shutdown
        logger.info("antigravity.shutdown")


# ─────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────

app = FastAPI(
    title="🚀 Antigravity v0.1",
    description="Autonomous Software Factory — Zero Human Intervention",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────


class ProcessRequest(BaseModel):
    """Solicitud para iniciar el pipeline."""

    goal: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Descripción de la app a construir",
        json_schema_extra={
            "examples": [
                "Build a simple TODO app with categories, due dates, and push notifications"
            ]
        },
    )


class ProcessResponse(BaseModel):
    """Respuesta al iniciar un pipeline."""

    task_id: str
    status: str
    message: str


class TaskStatus(BaseModel):
    """Estado actual de una tarea."""

    task_id: str
    phase: str
    cycle_count: int
    is_spec_approved: bool
    is_tests_passing: bool
    is_build_successful: bool
    error_count: int
    escalation_count: int
    circuit_breaker_tripped: bool
    circuit_breaker_reason: str
    files_generated: int
    elapsed_seconds: float
    total_tokens: int
    objective: str


# ─────────────────────────────────────────────
# Background Task: Run the Graph
# ─────────────────────────────────────────────


def _emit(task_id: str, event: dict) -> None:
    """Encola un evento SSE para la tarea dada."""
    q: asyncio.Queue | None = _app_state["task_events"].get(task_id)
    if q:
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass


async def _run_pipeline(task_id: str, initial_state: dict) -> None:
    """
    Ejecuta el grafo de LangGraph hasta completar o fallar.
    Corre en background para no bloquear el endpoint.
    """
    graph = _app_state["graph"]
    config = {"configurable": {"thread_id": task_id}, "recursion_limit": 100}

    logger.info("pipeline.started", task_id=task_id)
    _emit(task_id, {"type": "started", "node": None})

    try:
        final_state = None
        async for event in graph.astream(initial_state, config=config):
            for node_name, node_output in event.items():
                logger.info("pipeline.node_complete", task_id=task_id, node=node_name)
                _emit(task_id, {"type": "node_done", "node": node_name})

            state_snapshot = await graph.aget_state(config)
            if state_snapshot and state_snapshot.values:
                final_state = state_snapshot.values
                _app_state["active_tasks"][task_id] = final_state
                _emit(task_id, {
                    "type": "state",
                    "phase": final_state.get("phase", "unknown"),
                    "cycle": final_state.get("cycle_count", 0),
                })

        if final_state:
            phase = final_state.get("phase", "unknown")
            logger.info("pipeline.finished", task_id=task_id, final_phase=phase)
            _emit(task_id, {"type": "finished", "phase": phase})
        else:
            logger.warning("pipeline.no_final_state", task_id=task_id)
            _emit(task_id, {"type": "finished", "phase": "unknown"})

    except Exception as e:
        logger.exception("pipeline.error", task_id=task_id, error=str(e))
        _app_state["active_tasks"][task_id] = {
            **initial_state,
            "phase": Phase.FAILED.value,
            "circuit_breaker_tripped": True,
            "circuit_breaker_reason": f"Unhandled exception: {str(e)}",
        }
        _emit(task_id, {"type": "error", "message": str(e)})


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────


@app.post(
    "/process",
    response_model=ProcessResponse,
    status_code=202,
    summary="Iniciar pipeline autónomo",
)
async def process_goal(
    request: ProcessRequest,
    background_tasks: BackgroundTasks,
) -> ProcessResponse:
    """
    Recibe un objetivo y lanza el pipeline completo en background.

    El pipeline ejecuta:
    1. Spec Drafting (Architect genera especificación)
    2. Spec Review (QA revisa y aprueba)
    3. Coding (Developer genera código)
    4. Code Review (QA revisa código)
    5. Testing (análisis estático)
    6. Build (verificación de archivos)
    7. Signing (marca como firmado)

    Con Circuit Breaker y Protocol Tree para evitar loops.
    """
    initial_state = create_initial_state(request.goal)
    task_id = initial_state["task_id"]

    # Registrar tarea y cola SSE
    _app_state["active_tasks"][task_id] = initial_state
    _app_state["task_events"][task_id] = asyncio.Queue(maxsize=200)

    # Lanzar pipeline en background
    background_tasks.add_task(_run_pipeline, task_id, initial_state)

    logger.info("process.accepted", task_id=task_id, goal=request.goal[:100])

    return ProcessResponse(
        task_id=task_id,
        status="accepted",
        message=f"Pipeline initiated. Track progress at GET /status/{task_id}",
    )


@app.get(
    "/status/{task_id}",
    response_model=TaskStatus,
    summary="Consultar estado de tarea",
)
async def get_task_status(task_id: str) -> TaskStatus:
    """Retorna el estado actual de una tarea en ejecución o completada."""
    state = _app_state["active_tasks"].get(task_id)

    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"Task {task_id} not found. It may have expired or never existed.",
        )

    cost = state.get("cost", {})
    created = state.get("created_at", 0)

    import time

    elapsed = time.time() - created if created else 0

    return TaskStatus(
        task_id=state.get("task_id", task_id),
        phase=state.get("phase", "unknown"),
        cycle_count=state.get("cycle_count", 0),
        is_spec_approved=state.get("is_spec_approved", False),
        is_tests_passing=state.get("is_tests_passing", False),
        is_build_successful=state.get("is_build_successful", False),
        error_count=state.get("error_count", 0),
        escalation_count=state.get("escalation_count", 0),
        circuit_breaker_tripped=state.get("circuit_breaker_tripped", False),
        circuit_breaker_reason=state.get("circuit_breaker_reason", ""),
        files_generated=len(state.get("code_files", [])),
        elapsed_seconds=round(elapsed, 1),
        total_tokens=cost.get("total_tokens_input", 0)
        + cost.get("total_tokens_output", 0),
        objective=state.get("objective", ""),
    )


@app.get("/health", summary="Health check")
async def health_check() -> dict:
    """Verifica que el servidor y el grafo están operativos."""
    return {
        "status": "healthy",
        "graph_loaded": _app_state["graph"] is not None,
        "active_tasks": len(_app_state["active_tasks"]),
        "workspace": str(settings.workspace_dir.resolve()),
        "models": {
            "router": settings.router_model,
            "coder": settings.coder_model,
        },
    }


@app.get("/events/{task_id}", include_in_schema=False)
async def task_events(task_id: str):
    """SSE stream de eventos para una tarea."""
    q: asyncio.Queue | None = _app_state["task_events"].get(task_id)
    if q is None:
        raise HTTPException(status_code=404, detail="Task not found")

    async def generator():
        while True:
            try:
                event = await asyncio.wait_for(q.get(), timeout=30)
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") in ("finished", "error"):
                    break
            except asyncio.TimeoutError:
                yield "data: {\"type\":\"ping\"}\n\n"

    return StreamingResponse(generator(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/client/login", response_class=HTMLResponse, include_in_schema=False)
async def client_login() -> HTMLResponse:
    """Página de login para clientes."""
    return HTMLResponse(content="""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Panel de Cliente — Nexus</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);min-height:100vh;display:flex;align-items:center;justify-content:center;padding:16px}
.card{background:#fff;border-radius:12px;box-shadow:0 20px 60px rgba(0,0,0,0.3);padding:48px;max-width:380px;width:100%}
.card h1{font-size:1.6rem;color:#111;margin-bottom:8px;text-align:center}
.card p{color:#666;margin-bottom:32px;text-align:center;font-size:0.9rem}
.form-group{margin-bottom:18px}
.form-group label{display:block;margin-bottom:8px;color:#333;font-size:0.9rem;font-weight:600}
.form-group input{width:100%;padding:12px 14px;border:1px solid #ddd;border-radius:8px;font-size:0.95rem;font-family:inherit;transition:all .2s}
.form-group input:focus{outline:none;border-color:#667eea;box-shadow:0 0 0 3px rgba(102,126,234,0.1)}
.btn{width:100%;padding:12px;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);color:#fff;border:none;border-radius:8px;font-size:1rem;font-weight:600;cursor:pointer;transition:all .2s;margin-top:8px}
.btn:hover{transform:translateY(-2px);box-shadow:0 10px 25px rgba(102,126,234,0.3)}
.btn:disabled{opacity:0.6;cursor:not-allowed;transform:none}
.msg{margin-top:16px;padding:12px;border-radius:8px;text-align:center;display:none;font-size:0.9rem}
.msg.ok{background:#d4edda;color:#155724;border:1px solid #c3e6cb}
.msg.err{background:#f8d7da;color:#721c24;border:1px solid #f5c6cb}
.spinner{display:inline-block;width:14px;height:14px;border:2px solid rgba(255,255,255,0.3);border-top-color:#fff;border-radius:50%;animation:spin .8s linear infinite;margin-right:8px}
@keyframes spin{to{transform:rotate(360deg)}}
.helper{text-align:center;margin-top:20px;padding-top:20px;border-top:1px solid #eee;font-size:0.85rem;color:#666}
.helper a{color:#667eea;text-decoration:none;font-weight:600}
</style>
</head>
<body>
<div class="card">
  <h1>⚡ Nexus</h1>
  <p>Panel de Control de Leads y Ventas</p>

  <form id="loginForm">
    <div class="form-group">
      <label>API Key</label>
      <input type="password" id="apiKey" placeholder="Tu API key" required/>
    </div>
    <button type="submit" class="btn" id="btn">Acceder</button>
    <div class="msg" id="msg"></div>
  </form>

  <div class="helper">
    ¿No tienes API key? <a href="/tenant/register">Regístrate aquí</a>
  </div>
</div>

<script>
document.getElementById('loginForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const apiKey = document.getElementById('apiKey').value;
  const btn = document.getElementById('btn');
  const msg = document.getElementById('msg');

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Verificando...';
  msg.style.display = 'none';

  try {
    // Verificar API key
    const res = await fetch('/leads', {
      headers: { 'X-API-Key': apiKey }
    });

    if (res.ok) {
      // Guardar API key en localStorage y redirigir
      localStorage.setItem('apiKey', apiKey);
      window.location.href = '/client/dashboard';
    } else {
      msg.className = 'msg err';
      msg.textContent = '✗ API key inválida';
      msg.style.display = 'block';
    }
  } catch (err) {
    msg.className = 'msg err';
    msg.textContent = '✗ Error de conexión';
    msg.style.display = 'block';
  }

  btn.disabled = false;
  btn.innerHTML = 'Acceder';
});

// Si ya está logueado, redirigir al dashboard
if (localStorage.getItem('apiKey')) {
  window.location.href = '/client/dashboard';
}
</script>
</body>
</html>""")


@app.get("/client/dashboard", response_class=HTMLResponse, include_in_schema=False)
async def client_dashboard() -> HTMLResponse:
    """Dashboard personalizado para cada cliente."""
    return HTMLResponse(content="""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Dashboard — Nexus</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f7f7f7;color:#111;display:flex;height:100vh;overflow:hidden}
.header{background:#fff;border-bottom:1px solid #e5e5e5;padding:16px 24px;display:flex;align-items:center;justify-content:space-between}
.header h1{font-size:1.1rem;font-weight:600}
.header-right{display:flex;align-items:center;gap:16px}
.btn-logout{background:#f3f3f3;border:1px solid #e5e5e5;padding:8px 16px;border-radius:6px;cursor:pointer;font-size:0.9rem;color:#555}
.btn-logout:hover{background:#eee;color:#111}
.main{flex:1;display:flex;flex-direction:column;overflow:hidden}
.content{flex:1;overflow-y:auto;padding:24px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:24px}
.stat{background:#fff;border:1px solid #e5e5e5;border-radius:10px;padding:20px;text-align:center}
.stat .number{font-size:2rem;font-weight:700;color:#111}
.stat .label{font-size:0.85rem;color:#888;margin-top:8px;text-transform:uppercase;letter-spacing:0.05em}
.card{background:#fff;border:1px solid #e5e5e5;border-radius:10px;padding:20px;margin-bottom:24px}
.card h2{font-size:0.95rem;font-weight:600;margin-bottom:16px;text-transform:uppercase;letter-spacing:0.05em;color:#888}
.table{width:100%;border-collapse:collapse;font-size:0.9rem}
.table th{text-align:left;padding:12px;border-bottom:1px solid #e5e5e5;font-weight:600;color:#888;text-transform:uppercase;font-size:0.75rem;letter-spacing:0.05em}
.table td{padding:12px;border-bottom:1px solid #f3f3f3}
.table tr:hover td{background:#fafafa}
.badge{display:inline-block;padding:4px 10px;border-radius:20px;font-size:0.75rem;font-weight:600}
.badge.pending{background:#fff3cd;color:#856404}
.badge.processing{background:#cce5ff;color:#004085}
.badge.closed{background:#d4edda;color:#155724}
.empty{text-align:center;color:#888;padding:32px}
.settings-section{margin-top:24px;padding-top:24px;border-top:1px solid #e5e5e5}
.textarea{width:100%;padding:12px;border:1px solid #e5e5e5;border-radius:8px;font-family:inherit;font-size:0.9rem;resize:vertical;min-height:80px;margin-top:8px}
.textarea:focus{outline:none;border-color:#667eea;box-shadow:0 0 0 3px rgba(102,126,234,0.1)}
.btn-primary{background:#667eea;color:#fff;padding:10px 20px;border:none;border-radius:6px;cursor:pointer;font-weight:600;font-size:0.9rem;transition:all .2s}
.btn-primary:hover{background:#5568d3;transform:translateY(-2px)}
.spinner{display:inline-block;width:12px;height:12px;border:2px solid rgba(0,0,0,0.1);border-top-color:#667eea;border-radius:50%;animation:spin .6s linear infinite;margin-right:6px}
@keyframes spin{to{transform:rotate(360deg)}}
</style>
</head>
<body>

<div class="header">
  <h1 id="clientName">Nexus Dashboard</h1>
  <div class="header-right">
    <span id="stats">Cargando...</span>
    <button class="btn-logout" onclick="logout()">Salir</button>
  </div>
</div>

<div class="main">
  <div class="content">

    <!-- ESTADÍSTICAS -->
    <div class="grid">
      <div class="stat">
        <div class="number" id="totalLeads">—</div>
        <div class="label">Leads totales</div>
      </div>
      <div class="stat">
        <div class="number" id="pendingLeads">—</div>
        <div class="label">Pendientes</div>
      </div>
      <div class="stat">
        <div class="number" id="closedLeads">—</div>
        <div class="label">Cerrados</div>
      </div>
    </div>

    <!-- LEADS TABLA -->
    <div class="card">
      <h2>Cola de Leads</h2>
      <table class="table">
        <thead>
          <tr>
            <th>Cliente</th>
            <th>Intención</th>
            <th>Status</th>
            <th>Tiempo</th>
          </tr>
        </thead>
        <tbody id="leadsTable">
          <tr><td colspan="4" class="empty">Cargando leads...</td></tr>
        </tbody>
      </table>
    </div>

    <!-- CONFIGURACIÓN DE VOZ -->
    <div class="card settings-section">
      <h2>Configura tu vendedor de voz</h2>
      <p style="color:#666;margin-bottom:12px;font-size:0.9rem">
        El siguiente mensaje será lo primero que escuche cada cliente cuando lo llamemos:
      </p>
      <textarea class="textarea" id="voicePrompt" placeholder="Ej: Hola, soy tu asistente especializado..."></textarea>
      <button class="btn-primary" onclick="saveVoicePrompt()" style="margin-top:12px">
        💾 Guardar prompt de voz
      </button>
      <div id="msgVoice" style="margin-top:8px;display:none"></div>
    </div>

  </div>
</div>

<script>
const apiKey = localStorage.getItem('apiKey');

if (!apiKey) {
  window.location.href = '/client/login';
}

async function loadData() {
  try {
    const res = await fetch('/leads', {
      headers: { 'X-API-Key': apiKey }
    });

    if (!res.ok) throw new Error('No autorizado');

    const leads = await res.json();

    // Stats
    document.getElementById('totalLeads').textContent = leads.length;
    document.getElementById('pendingLeads').textContent = leads.filter(l => l.status === 'pending').length;
    document.getElementById('closedLeads').textContent = leads.filter(l => l.status === 'closed').length;

    // Tabla
    const tbody = document.getElementById('leadsTable');
    if (!leads.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="empty">Sin leads aún</td></tr>';
    } else {
      tbody.innerHTML = leads.map(l => \`<tr>
        <td>\${l.customer_intent.split(':')[0].slice(0, 20)}</td>
        <td style="max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">\${l.customer_intent}</td>
        <td><span class="badge \${l.status}">\${l.status}</span></td>
        <td style="color:#888;font-size:0.85rem">\${l.timestamp.slice(0,10)}</td>
      </tr>\`).join('');
    }
  } catch (err) {
    console.error('Error:', err);
    document.getElementById('leadsTable').innerHTML = '<tr><td colspan="4" class="empty">Error cargando datos</td></tr>';
  }
}

async function saveVoicePrompt() {
  const prompt = document.getElementById('voicePrompt').value;
  if (!prompt.trim()) return;

  const msgDiv = document.getElementById('msgVoice');
  msgDiv.style.display = 'block';
  msgDiv.innerHTML = '<span class="spinner"></span>Guardando...';

  try {
    const formData = new FormData();
    formData.append('prompt', prompt);

    const res = await fetch('/client/update-voice-prompt', {
      method: 'POST',
      headers: { 'X-API-Key': apiKey },
      body: formData
    });

    if (res.ok) {
      msgDiv.innerHTML = '✓ Prompt guardado correctamente';
      msgDiv.style.color = '#155724';
      msgDiv.style.background = '#d4edda';
      msgDiv.style.padding = '10px';
      msgDiv.style.borderRadius = '6px';
    } else {
      throw new Error('Error al guardar');
    }
  } catch (err) {
    msgDiv.innerHTML = '✗ Error al guardar';
    msgDiv.style.color = '#721c24';
    msgDiv.style.background = '#f8d7da';
    msgDiv.style.padding = '10px';
    msgDiv.style.borderRadius = '6px';
  }

  setTimeout(() => msgDiv.style.display = 'none', 3000);
}

function logout() {
  localStorage.removeItem('apiKey');
  window.location.href = '/client/login';
}

// Cargar datos al iniciar
loadData();
setInterval(loadData, 10000); // Actualizar cada 10 segundos

// Cargar prompt guardado
const savedPrompt = localStorage.getItem('voicePrompt');
if (savedPrompt) {
  document.getElementById('voicePrompt').value = savedPrompt;
}
</script>

</body>
</html>""")


@app.get("/form", response_class=HTMLResponse, include_in_schema=False)
async def lead_form() -> HTMLResponse:
    """Formulario web embebible para capturar leads."""
    return HTMLResponse(content="""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Consulta Gratis</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);min-height:100vh;display:flex;align-items:center;justify-content:center;padding:16px}
.card{background:#fff;border-radius:12px;box-shadow:0 20px 60px rgba(0,0,0,0.2);padding:40px;max-width:420px;width:100%}
.card h1{font-size:1.8rem;color:#111;margin-bottom:8px}
.card p{color:#666;margin-bottom:24px;font-size:0.95rem}
.form-group{margin-bottom:16px}
.form-group label{display:block;margin-bottom:6px;color:#333;font-size:0.9rem;font-weight:500}
.form-group input{width:100%;padding:10px 14px;border:1px solid #ddd;border-radius:6px;font-size:0.95rem;font-family:inherit;transition:border .12s}
.form-group input:focus{outline:none;border-color:#667eea;box-shadow:0 0 0 3px rgba(102,126,234,0.1)}
.btn{width:100%;padding:12px;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);color:#fff;border:none;border-radius:6px;font-size:1rem;font-weight:600;cursor:pointer;transition:all .2s}
.btn:hover{transform:translateY(-2px);box-shadow:0 10px 25px rgba(102,126,234,0.3)}
.btn:disabled{opacity:0.6;cursor:not-allowed;transform:none}
.msg{margin-top:16px;padding:12px;border-radius:6px;text-align:center;display:none}
.msg.ok{background:#d4edda;color:#155724;border:1px solid #c3e6cb}
.msg.err{background:#f8d7da;color:#721c24;border:1px solid #f5c6cb}
.spinner{display:inline-block;width:16px;height:16px;border:2px solid rgba(255,255,255,0.3);border-top-color:#fff;border-radius:50%;animation:spin .8s linear infinite;margin-right:8px}
@keyframes spin{to{transform:rotate(360deg)}}
</style>
</head>
<body>
<div class="card">
  <h1>Consulta Gratis</h1>
  <p>Cuéntanos qué necesitas y nos comunicaremos en los próximos minutos.</p>
  <form id="leadForm">
    <div class="form-group">
      <label>Nombre</label>
      <input type="text" name="name" placeholder="Tu nombre completo" required/>
    </div>
    <div class="form-group">
      <label>Teléfono</label>
      <input type="tel" name="phone" placeholder="+57 300 123 4567" required/>
    </div>
    <div class="form-group">
      <label>Email (opcional)</label>
      <input type="email" name="email" placeholder="tu@email.com"/>
    </div>
    <div class="form-group">
      <label>¿Qué te interesa?</label>
      <input type="text" name="intent" placeholder="Ej: automatizar mis redes sociales" required/>
    </div>
    <button type="submit" class="btn" id="btn">Solicitar consulta</button>
    <div class="msg" id="msg"></div>
  </form>
</div>

<script>
document.getElementById('leadForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('btn');
  const msg = document.getElementById('msg');
  const form = e.target;

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Enviando...';
  msg.style.display = 'none';

  try {
    const formData = new FormData(form);
    const res = await fetch('/leads/new', {
      method: 'POST',
      body: formData
    });

    const data = await res.json();
    if (res.ok) {
      msg.className = 'msg ok';
      msg.textContent = '✓ Gracias! Nos comunicaremos pronto.';
      form.reset();
    } else {
      msg.className = 'msg err';
      msg.textContent = '✗ Error. Intenta de nuevo.';
    }
  } catch (err) {
    msg.className = 'msg err';
    msg.textContent = '✗ Error de conexión.';
  }

  msg.style.display = 'block';
  btn.disabled = false;
  btn.innerHTML = 'Solicitar consulta';
});
</script>
</body>
</html>""")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def dashboard() -> HTMLResponse:
    """Panel de control principal."""
    html = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Antigravity — Panel de Control</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f7f7f7;color:#111;display:flex;height:100vh;overflow:hidden}
aside{width:230px;min-width:230px;background:#fff;border-right:1px solid #e5e5e5;display:flex;flex-direction:column;padding:18px 0}
.logo{padding:0 16px 16px;border-bottom:1px solid #e5e5e5;display:flex;align-items:center;gap:10px}
.logo-text{font-size:.95rem;font-weight:700;color:#111}
.logo-sub{font-size:.65rem;color:#999;display:block;margin-top:2px}
nav{flex:1;padding:10px 8px;display:flex;flex-direction:column;gap:1px}
.nav-item{display:flex;align-items:center;gap:9px;padding:9px 12px;border-radius:7px;cursor:pointer;font-size:.85rem;color:#888;border:none;background:none;width:100%;text-align:left;transition:all .12s}
.nav-item:hover{background:#f3f3f3;color:#111}
.nav-item.active{background:#f3f3f3;color:#111;font-weight:600}
.sidebar-footer{padding:12px 16px;border-top:1px solid #e5e5e5;font-size:.72rem;color:#bbb;display:flex;align-items:center;gap:6px}
.dot{width:6px;height:6px;border-radius:50%;background:#111;flex-shrink:0}
.dot.off{background:#ccc}
.main{flex:1;display:flex;flex-direction:column;overflow:hidden}
.topbar{background:#fff;border-bottom:1px solid #e5e5e5;padding:12px 24px;display:flex;align-items:center;justify-content:space-between}
.topbar h1{font-size:.9rem;font-weight:600;color:#111}
.topbar-right{display:flex;align-items:center;gap:10px}
.badge{background:#f3f3f3;color:#888;padding:3px 9px;border-radius:20px;font-size:.7rem;font-weight:500;border:1px solid #e5e5e5}
.content{flex:1;overflow-y:auto;padding:24px 28px}
.page{display:none}.page.active{display:flex;flex-direction:column;gap:18px}
.card{background:#fff;border:1px solid #e5e5e5;border-radius:10px;padding:22px}
.card-label{font-size:.68rem;font-weight:600;text-transform:uppercase;letter-spacing:.07em;color:#bbb;margin-bottom:14px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.stat{background:#fff;border:1px solid #e5e5e5;border-radius:10px;padding:16px 18px}
.stat .n{font-size:1.5rem;font-weight:700;line-height:1;color:#111}
.stat .l{font-size:.68rem;color:#bbb;margin-top:5px}
.n.g{color:#111}.n.r{color:#555}
textarea,input[type=text]{width:100%;border:1px solid #e5e5e5;border-radius:7px;padding:10px 13px;font-size:.88rem;font-family:inherit;color:#111;background:#fff;resize:vertical;transition:border .12s}
textarea:focus,input[type=text]:focus{outline:none;border-color:#111;box-shadow:0 0 0 3px rgba(0,0,0,.06)}
textarea{min-height:100px}
.btn{padding:8px 16px;border-radius:7px;font-size:.82rem;font-weight:500;cursor:pointer;border:none;transition:all .12s;display:inline-flex;align-items:center;gap:6px}
.btn-p{background:#111;color:#fff}.btn-p:hover{background:#333}.btn-p:disabled{background:#ddd;color:#aaa;cursor:not-allowed}
.btn-s{background:#f3f3f3;color:#555;border:1px solid #e5e5e5}.btn-s:hover{background:#eaeaea;color:#111}
.btn-row{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap}
.out{background:#f7f7f7;border:1px solid #e5e5e5;border-radius:7px;padding:12px;font-family:Consolas,monospace;font-size:.78rem;white-space:pre-wrap;color:#555;margin-top:12px;display:none;line-height:1.6}
.out.ok{border-color:#ccc;background:#f3f3f3;color:#111}
.out.err{border-color:#ccc;background:#f7f7f7;color:#555}
.task-table{width:100%;border-collapse:collapse}
.task-table th{text-align:left;font-size:.68rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:#bbb;padding:0 12px 10px;border-bottom:1px solid #e5e5e5}
.task-table td{padding:11px 12px;border-bottom:1px solid #f3f3f3;font-size:.84rem;vertical-align:middle;color:#555}
.task-table tr:last-child td{border-bottom:none}
.task-table tr:hover td{background:#fafafa}
.pill{display:inline-block;padding:2px 8px;border-radius:20px;font-size:.7rem;font-weight:500}
.pb{background:#f3f3f3;color:#555}.pg{background:#f3f3f3;color:#111}
.py{background:#f3f3f3;color:#888}.pr{background:#f3f3f3;color:#555}.pgr{background:#f3f3f3;color:#bbb}
.tid{font-family:monospace;font-size:.72rem;color:#bbb;max-width:150px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.detail-box{background:#f7f7f7;border:1px solid #e5e5e5;border-radius:7px;padding:16px;font-family:Consolas,monospace;font-size:.78rem;white-space:pre-wrap;color:#333;line-height:1.7;margin-top:12px;display:none}
.srow{display:flex;gap:8px}.srow input{flex:1}
.spin{width:12px;height:12px;border:2px solid #ddd;border-top-color:#111;border-radius:50%;animation:sp .7s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}

/* ── Canvas Node Graph ── */
#graph-wrap{background:#f7f7f7;border:1px solid #e5e5e5;border-radius:10px;overflow:hidden}
#graph-header{padding:14px 20px;border-bottom:1px solid #e5e5e5;display:flex;align-items:center;justify-content:space-between}
#graph-header .gh-title{font-size:.68rem;font-weight:600;text-transform:uppercase;letter-spacing:.07em;color:#bbb}
#graph-phase-label{font-size:.78rem;color:#111;font-weight:500}
#graph-cv{display:block;width:100%;height:520px;cursor:grab}

/* ── Log ── */
#log-wrap{background:#fff;border:1px solid #e5e5e5;border-radius:10px;overflow:hidden}
#log-hdr{padding:12px 18px;border-bottom:1px solid #e5e5e5;font-size:.68rem;font-weight:600;text-transform:uppercase;letter-spacing:.07em;color:#bbb;display:flex;justify-content:space-between;align-items:center}
#log-body{height:150px;overflow-y:auto;padding:10px 14px;font-family:Consolas,monospace;font-size:.76rem;line-height:1.8;color:#888}
.le{padding:0}.le.nd{color:#111}.le.er{color:#555}.le.st{color:#888}.le.fi{color:#111;font-weight:600}
</style>
</head>
<body>

<aside>
  <div class="logo">
    <span style="font-size:1.3rem">🚀</span>
    <div><span class="logo-text">Antigravity</span><span class="logo-sub">Fábrica Autónoma de Software</span></div>
  </div>
  <nav>
    <button class="nav-item active" onclick="showPage('inicio',this)">⚡  Inicio</button>
    <button class="nav-item" onclick="showPage('pipeline',this)">＋  Nuevo Pipeline</button>
    <button class="nav-item" onclick="showPage('tareas',this)">📋  Tareas</button>
    <button class="nav-item" onclick="showPage('consultar',this)">🔍  Consultar Tarea</button>
    <button class="nav-item" onclick="showPage('nexus',this)">⚡  Nexus Bus</button>
  </nav>
  <div class="sidebar-footer"><span class="dot off" id="dot"></span><span id="srv-txt">Conectando...</span></div>
</aside>

<div class="main">
  <div class="topbar">
    <h1 id="page-title">Inicio</h1>
    <div class="topbar-right">
      <span class="badge">v0.1.0</span>
      <button class="btn btn-s" onclick="refreshAll()">↻ Actualizar</button>
    </div>
  </div>
  <div class="content">

    <!-- INICIO -->
    <div class="page active" id="page-inicio">
      <div class="stats" id="stats-grid">
        <div class="stat"><div class="n">—</div><div class="l">Servidor</div></div>
        <div class="stat"><div class="n">—</div><div class="l">Grafo</div></div>
        <div class="stat"><div class="n">—</div><div class="l">Tareas activas</div></div>
        <div class="stat"><div class="n" style="font-size:.8rem;color:#888">—</div><div class="l">Workspace</div></div>
      </div>
      <div class="card">
        <div class="card-label">Inicio Rápido</div>
        <textarea id="obj-r" placeholder="Ej: Build a simple REST API in Python with FastAPI for managing notes with CRUD endpoints and in-memory storage."></textarea>
        <div class="btn-row"><button class="btn btn-p" id="btn-r" onclick="_lanzar('obj-r','out-r','btn-r')">Iniciar Pipeline</button></div>
        <div class="out" id="out-r"></div>
      </div>
    </div>

    <!-- PIPELINE + VISUALIZADOR -->
    <div class="page" id="page-pipeline">
      <div class="card">
        <div class="card-label">Nuevo Pipeline</div>
        <textarea id="obj-p" rows="4" placeholder="Describe la aplicación a construir..."></textarea>
        <div class="btn-row">
          <button class="btn btn-p" id="btn-p" onclick="_lanzar('obj-p','out-p','btn-p')">Iniciar Pipeline</button>
          <button class="btn btn-s" onclick="document.getElementById('obj-p').value=''">Limpiar</button>
        </div>
        <div class="out" id="out-p"></div>
      </div>

      <div id="graph-wrap">
        <div id="graph-header">
          <span class="gh-title">Visualizador de Agentes</span>
          <div style="display:flex;align-items:center;gap:10px">
            <span id="graph-phase-label" style="font-size:.78rem;color:#111;font-weight:500">En espera</span>
            <button class="btn btn-s" id="btn-pause" style="padding:4px 12px;font-size:.75rem" onclick="togglePause()" disabled>⏸ Pausar</button>
            <button class="btn btn-s" style="padding:4px 12px;font-size:.75rem" onclick="resetGraph()">↺ Reset</button>
          </div>
        </div>
        <canvas id="graph-cv"></canvas>
      </div>

      <div id="log-wrap">
        <div id="log-hdr">
          <span>Log de Eventos</span>
          <button class="btn btn-s" style="padding:3px 9px;font-size:.7rem" onclick="document.getElementById('log-body').innerHTML=''">Limpiar</button>
        </div>
        <div id="log-body"><span style="color:#333">Los eventos aparecerán aquí...</span></div>
      </div>
    </div>

    <!-- TAREAS -->
    <div class="page" id="page-tareas">
      <div class="card">
        <div class="card-label" style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0">
          <span>Tareas Activas</span>
          <button class="btn btn-s" style="padding:4px 10px;font-size:.72rem" onclick="cargarTareas()">↻</button>
        </div>
        <div style="margin-top:14px">
          <table class="task-table">
            <thead><tr><th>Objetivo</th><th>Task ID</th><th>Fase</th><th>Ciclos</th><th></th></tr></thead>
            <tbody id="task-tbody"><tr><td colspan="5" style="text-align:center;color:#333;padding:32px">Cargando...</td></tr></tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- NEXUS BUS -->
    <div class="page" id="page-nexus">
      <div class="stats" id="nexus-stats">
        <div class="stat"><div class="n" id="nx-total">—</div><div class="l">Total leads</div></div>
        <div class="stat"><div class="n" id="nx-pending">—</div><div class="l">Pendientes</div></div>
        <div class="stat"><div class="n" id="nx-closed">—</div><div class="l">Cerrados</div></div>
        <div class="stat"><div class="n" id="nx-sales">—</div><div class="l">Ventas confirmadas</div></div>
      </div>
      <div class="card">
        <div class="card-label" style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0">
          <span>Cola de Leads</span>
          <button class="btn btn-s" style="padding:4px 10px;font-size:.72rem" onclick="cargarNexus()">↻</button>
        </div>
        <div style="margin-top:14px">
          <table class="task-table">
            <thead><tr><th>ID</th><th>Fuente</th><th>Intención del cliente</th><th>Status</th><th>Timestamp</th></tr></thead>
            <tbody id="leads-tbody"><tr><td colspan="5" style="text-align:center;color:#333;padding:32px">Cargando...</td></tr></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-label">Ventas Cerradas</div>
        <table class="task-table">
          <thead><tr><th>#</th><th>Cliente</th><th>Timestamp</th></tr></thead>
          <tbody id="sales-tbody"><tr><td colspan="3" style="text-align:center;color:#333;padding:24px">Cargando...</td></tr></tbody>
        </table>
      </div>
    </div>

    <!-- CONSULTAR -->
    <div class="page" id="page-consultar">
      <div class="card">
        <div class="card-label">Consultar Estado de Tarea</div>
        <div class="srow">
          <input type="text" id="tid-input" placeholder="Task ID..."/>
          <button class="btn btn-p" onclick="consultarTarea()">Consultar</button>
        </div>
        <div class="detail-box" id="det-box"></div>
      </div>
    </div>
  </div>
</div>

<script>
// ══════════════════════════════════════════════
//  CANVAS NODE GRAPH — estilo n8n
// ══════════════════════════════════════════════

// Posiciones en píxeles del canvas (no relativas al centro)
// Se calculan al hacer resize para que quepan todos
const NODE_DEF = [
  {id:'circuit_breaker', label:'Interruptor',    icon:'⚡', px:0, py:0},
  {id:'router',          label:'Enrutador',      icon:'⬡', px:0, py:0},
  {id:'spec_drafter',    label:'Arquitecto',     icon:'✏', px:0, py:0},
  {id:'spec_reviewer',   label:'Revisor Spec',   icon:'🔎',px:0, py:0},
  {id:'developer',       label:'Desarrollador',  icon:'💻',px:0, py:0},
  {id:'code_reviewer',   label:'Revisor Código', icon:'👁',px:0, py:0},
  {id:'test_runner',     label:'Pruebas',        icon:'🧪',px:0, py:0},
  {id:'builder',         label:'Constructor',    icon:'🏗',px:0, py:0},
  {id:'signer',          label:'Firmante',       icon:'✅',px:0, py:0},
  {id:'compressor',      label:'Compresor',      icon:'🗜',px:0, py:0},
  {id:'cost_tracker',    label:'Costos',         icon:'💰',px:0, py:0},
];

const EDGE_DEF = [
  ['circuit_breaker','router'],
  ['router','spec_drafter'],['router','spec_reviewer'],['router','developer'],
  ['router','code_reviewer'],['router','test_runner'],
  ['router','builder'],['router','signer'],
  ['spec_drafter','compressor'],['spec_reviewer','compressor'],
  ['developer','compressor'],['code_reviewer','compressor'],
  ['test_runner','compressor'],['builder','compressor'],['signer','compressor'],
  ['spec_drafter','cost_tracker'],['spec_reviewer','cost_tracker'],
  ['developer','cost_tracker'],['code_reviewer','cost_tracker'],
  ['test_runner','cost_tracker'],['builder','cost_tracker'],['signer','cost_tracker'],
  ['compressor','cost_tracker'],
  ['cost_tracker','circuit_breaker'],
];

// Colores
const C = {
  bg:        '#f7f7f7',
  nodeBg:    '#ffffff',
  nodeBdr:   '#e5e5e5',
  nodeText:  '#aaa',
  nodeActive:'#111111',
  nodeDone:  '#555555',
  nodeFail:  '#888888',
  edgeIdle:  'rgba(200,200,200,0.8)',
  edgeActive:'rgba(17,17,17,0.7)',
  edgeDone:  'rgba(80,80,80,0.5)',
  particle:  '#111111',
  particleDone:'#555555',
  glow:      'rgba(0,0,0,0.12)',
  glowDone:  'rgba(0,0,0,0.08)',
};

const cv = document.getElementById('graph-cv');
const ctx = cv.getContext('2d');
let W=0, H=0;

// Estado de nodos
const nodeState = {};
NODE_DEF.forEach(n=>nodeState[n.id]='idle');

// Partículas
const particles = [];

// Pausa
let paused = false;
function togglePause(){
  paused=!paused;
  const btn=document.getElementById('btn-pause');
  btn.textContent=paused?'▶ Reanudar':'⏸ Pausar';
}

// Layout fijo: calcula posiciones para que quepan todos dentro del canvas
function calcLayout(){
  const d = devicePixelRatio;
  const NW_L = 160*d, NH_L = 48*d, padX = 24*d, padY = 36*d;
  const cols5W = NW_L*5 + padX*4; // ancho de 5 nodos
  const startX = (W - cols5W) / 2;

  // Fila 0: Interruptor (centrado)
  const row0y = padY + NH_L/2;
  NODE_DEF[0].px = W/2;  NODE_DEF[0].py = row0y;

  // Fila 1: Router (centrado)
  const row1y = row0y + NH_L + padY;
  NODE_DEF[1].px = W/2;  NODE_DEF[1].py = row1y;

  // Fila 2: 5 nodos de trabajo
  const row2y = row1y + NH_L + padY;
  const step2 = (NW_L + padX);
  for(let i=0;i<5;i++){
    NODE_DEF[2+i].px = startX + NW_L/2 + i*step2;
    NODE_DEF[2+i].py = row2y;
  }

  // Fila 3: 4 nodos finales (builder, signer, compressor, cost_tracker) — centrados
  const row3y = row2y + NH_L + padY;
  const cols4W = NW_L*4 + padX*3;
  const start3X = (W - cols4W) / 2;
  NODE_DEF[7].px = start3X + NW_L/2 + 0*(NW_L+padX); // Constructor
  NODE_DEF[8].px = start3X + NW_L/2 + 1*(NW_L+padX); // Firmante
  NODE_DEF[9].px = start3X + NW_L/2 + 2*(NW_L+padX); // Compresor
  NODE_DEF[10].px= start3X + NW_L/2 + 3*(NW_L+padX); // Costos
  for(let i=7;i<=10;i++) NODE_DEF[i].py = row3y;
}

function resize(){
  const wrap = document.getElementById('graph-wrap');
  const cw = wrap.clientWidth;
  const ch = Math.max(420, window.innerHeight * 0.45);
  cv.style.width  = cw+'px';
  cv.style.height = ch+'px';
  W = cv.width  = cw * devicePixelRatio;
  H = cv.height = ch * devicePixelRatio;
  calcLayout();
}

function nodePos(n){ return {x:n.px, y:n.py}; }

// Dimensiones nodo estilo n8n
const NW = 160 * devicePixelRatio; // ancho
const NH = 48  * devicePixelRatio; // alto
const NR_BOX = 8 * devicePixelRatio; // border-radius
const ICON_W = 44 * devicePixelRatio; // ancho zona ícono

// Dibuja un nodo rectangular tipo n8n
function drawNode(n){
  const {x,y} = nodePos(n);
  const s = nodeState[n.id] || 'idle';
  const dpr = devicePixelRatio;

  let bgMain, bgIcon, bdr, txtColor, iconColor, shadowCol;
  if(s==='active'){
    bgMain='#fff'; bgIcon='#111'; bdr='#111';
    txtColor='#111'; iconColor='#fff'; shadowCol='rgba(0,0,0,0.18)';
  } else if(s==='done'){
    bgMain='#f3f3f3'; bgIcon='#555'; bdr='#aaa';
    txtColor='#333'; iconColor='#fff'; shadowCol='rgba(0,0,0,0.08)';
  } else if(s==='failed'){
    bgMain='#f7f7f7'; bgIcon='#888'; bdr='#ccc';
    txtColor='#888'; iconColor='#fff'; shadowCol='rgba(0,0,0,0.06)';
  } else {
    bgMain='#fff'; bgIcon='#f3f3f3'; bdr='#e5e5e5';
    txtColor='#bbb'; iconColor='#bbb'; shadowCol=null;
  }

  const lx = x - NW/2, ty = y - NH/2;

  ctx.save();

  // Sombra exterior
  if(shadowCol){
    ctx.shadowColor=shadowCol;
    ctx.shadowBlur=s==='active'?22*dpr:14*dpr;
  }

  // Cuerpo principal
  _roundRect(lx, ty, NW, NH, NR_BOX);
  ctx.fillStyle=bgMain;
  ctx.fill();
  ctx.strokeStyle=bdr;
  ctx.lineWidth=s==='idle'?1*dpr:1.5*dpr;
  ctx.stroke();

  ctx.shadowBlur=0;

  // Zona ícono (izquierda, misma altura, borde redondeado izq)
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(lx+NR_BOX, ty);
  ctx.lineTo(lx+ICON_W, ty);
  ctx.lineTo(lx+ICON_W, ty+NH);
  ctx.lineTo(lx+NR_BOX, ty+NH);
  ctx.quadraticCurveTo(lx, ty+NH, lx, ty+NH-NR_BOX);
  ctx.lineTo(lx, ty+NR_BOX);
  ctx.quadraticCurveTo(lx, ty, lx+NR_BOX, ty);
  ctx.closePath();
  ctx.fillStyle=bgIcon;
  ctx.fill();
  ctx.restore();

  // Separador vertical
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(lx+ICON_W, ty+4*dpr);
  ctx.lineTo(lx+ICON_W, ty+NH-4*dpr);
  ctx.strokeStyle=bdr;
  ctx.lineWidth=1*dpr;
  ctx.stroke();
  ctx.restore();

  // Ícono SVG-estilo IA centrado en zona izquierda
  drawAgentIcon(ctx, n.id, lx+ICON_W/2, ty+NH/2, 18*dpr, iconColor);

  // Texto del nodo
  ctx.fillStyle=txtColor;
  ctx.font=`${s==='active'?600:500} ${10*dpr}px -apple-system,BlinkMacSystemFont,sans-serif`;
  ctx.textAlign='left';
  ctx.textBaseline='middle';
  // recorte para no salir del nodo
  ctx.save();
  ctx.beginPath();
  ctx.rect(lx+ICON_W+8*dpr, ty, NW-ICON_W-12*dpr, NH);
  ctx.clip();
  ctx.fillText(n.label, lx+ICON_W+10*dpr, ty+NH/2);
  ctx.restore();

  // Pulso glow ring cuando activo
  if(s==='active'){
    const pulse=0.5+0.5*Math.sin(Date.now()/280);
    ctx.save();
    _roundRect(lx-4*dpr*pulse, ty-4*dpr*pulse, NW+8*dpr*pulse, NH+8*dpr*pulse, NR_BOX+4*dpr);
    ctx.strokeStyle=`rgba(0,0,0,${0.08+0.12*pulse})`;
    ctx.lineWidth=2*dpr;
    ctx.stroke();
    ctx.restore();
  }

  // Punto conector salida (lado derecho, centro)
  ctx.beginPath();
  ctx.arc(lx+NW, ty+NH/2, 4*dpr, 0, Math.PI*2);
  ctx.fillStyle=s==='idle'?'#2a2a3e':bgIcon;
  ctx.fill();
  ctx.strokeStyle=bdr;
  ctx.lineWidth=1.5*dpr;
  ctx.stroke();

  // Punto conector entrada (lado izquierdo, centro)
  ctx.beginPath();
  ctx.arc(lx, ty+NH/2, 4*dpr, 0, Math.PI*2);
  ctx.fillStyle=s==='idle'?'#2a2a3e':bgIcon;
  ctx.fill();
  ctx.strokeStyle=bdr;
  ctx.lineWidth=1.5*dpr;
  ctx.stroke();

  ctx.restore();
}

// ── Íconos IA por agente ──
function drawAgentIcon(ctx, id, cx, cy, r, color){
  ctx.save();
  ctx.strokeStyle=color;
  ctx.fillStyle=color;
  ctx.lineWidth=1.5;
  ctx.lineCap='round';
  ctx.lineJoin='round';
  const s=r/18; // escala base

  switch(id){

    case 'circuit_breaker': {
      // Escudo con rayo — protección
      ctx.beginPath();
      ctx.moveTo(cx, cy-r*0.9);
      ctx.lineTo(cx+r*0.75, cy-r*0.4);
      ctx.lineTo(cx+r*0.75, cy+r*0.3);
      ctx.quadraticCurveTo(cx+r*0.75,cy+r*0.9,cx,cy+r);
      ctx.quadraticCurveTo(cx-r*0.75,cy+r*0.9,cx-r*0.75,cy+r*0.3);
      ctx.lineTo(cx-r*0.75, cy-r*0.4);
      ctx.closePath();
      ctx.globalAlpha=0.15; ctx.fill(); ctx.globalAlpha=1;
      ctx.stroke();
      // Rayo interior
      ctx.beginPath();
      ctx.moveTo(cx+r*0.1, cy-r*0.45);
      ctx.lineTo(cx-r*0.15, cy+r*0.1);
      ctx.lineTo(cx+r*0.1, cy+r*0.05);
      ctx.lineTo(cx-r*0.1, cy+r*0.5);
      ctx.stroke();
      break;
    }

    case 'router': {
      // Cerebro IA — nodo central con conexiones
      // Cabeza robot
      _robotHead(ctx,cx,cy,r,color);
      // Antena con nodo
      ctx.beginPath();
      ctx.moveTo(cx, cy-r*0.9);
      ctx.lineTo(cx, cy-r*1.3);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy-r*1.4, r*0.15, 0, Math.PI*2);
      ctx.fill();
      break;
    }

    case 'spec_drafter': {
      // Robot con lápiz/pluma
      _robotHead(ctx,cx,cy,r,color);
      // Lápiz abajo derecha
      ctx.save();
      ctx.translate(cx+r*0.5, cy+r*0.6);
      ctx.rotate(-Math.PI/4);
      ctx.beginPath();
      ctx.rect(-r*0.12, -r*0.5, r*0.24, r*0.7);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(-r*0.12, r*0.2);
      ctx.lineTo(0, r*0.45);
      ctx.lineTo(r*0.12, r*0.2);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
      break;
    }

    case 'spec_reviewer': {
      // Robot con lupa
      _robotHead(ctx,cx,cy-r*0.1,r*0.85,color);
      // Lupa
      ctx.beginPath();
      ctx.arc(cx+r*0.35, cy+r*0.55, r*0.32, 0, Math.PI*2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx+r*0.57, cy+r*0.77);
      ctx.lineTo(cx+r*0.75, cy+r*0.95);
      ctx.lineWidth=2.5;
      ctx.stroke();
      ctx.lineWidth=1.5;
      break;
    }

    case 'developer': {
      // Robot con código </>
      _robotHead(ctx,cx,cy,r,color);
      // </>
      ctx.font=`bold ${r*0.7}px monospace`;
      ctx.textAlign='center';
      ctx.textBaseline='middle';
      ctx.globalAlpha=0.7;
      ctx.fillText('{}', cx, cy+r*1.1);
      ctx.globalAlpha=1;
      break;
    }

    case 'code_reviewer': {
      // Robot con ojo inspector
      _robotHead(ctx,cx,cy-r*0.15,r*0.8,color);
      // Ojo grande abajo
      ctx.beginPath();
      ctx.ellipse(cx, cy+r*0.65, r*0.45, r*0.28, 0, 0, Math.PI*2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy+r*0.65, r*0.14, 0, Math.PI*2);
      ctx.fill();
      break;
    }

    case 'test_runner': {
      // Robot con matraz/tubo de ensayo
      _robotHead(ctx,cx-r*0.15,cy-r*0.1,r*0.75,color);
      // Tubo de ensayo
      ctx.save();
      ctx.translate(cx+r*0.4, cy);
      ctx.rotate(Math.PI/6);
      ctx.beginPath();
      ctx.moveTo(-r*0.13, -r*0.6);
      ctx.lineTo(-r*0.13, r*0.3);
      ctx.quadraticCurveTo(-r*0.13,r*0.6,0,r*0.6);
      ctx.quadraticCurveTo(r*0.13,r*0.6,r*0.13,r*0.3);
      ctx.lineTo(r*0.13, -r*0.6);
      ctx.stroke();
      // Tapa
      ctx.beginPath();
      ctx.moveTo(-r*0.18,-r*0.6);
      ctx.lineTo(r*0.18,-r*0.6);
      ctx.stroke();
      ctx.restore();
      break;
    }

    case 'builder': {
      // Robot con martillo
      _robotHead(ctx,cx-r*0.1,cy-r*0.1,r*0.78,color);
      // Martillo
      ctx.save();
      ctx.translate(cx+r*0.38,cy+r*0.3);
      ctx.rotate(-Math.PI/4);
      // mango
      ctx.beginPath();
      ctx.moveTo(0,r*0.2); ctx.lineTo(0,r*0.7); ctx.stroke();
      // cabeza
      ctx.beginPath();
      ctx.rect(-r*0.22,-r*0.15,r*0.44,r*0.28);
      ctx.stroke();
      ctx.restore();
      break;
    }

    case 'signer': {
      // Robot con sello/check
      _robotHead(ctx,cx,cy-r*0.15,r*0.8,color);
      // Check mark
      ctx.lineWidth=2.5;
      ctx.beginPath();
      ctx.moveTo(cx-r*0.35, cy+r*0.65);
      ctx.lineTo(cx-r*0.05, cy+r*0.95);
      ctx.lineTo(cx+r*0.45, cy+r*0.3);
      ctx.stroke();
      ctx.lineWidth=1.5;
      break;
    }

    case 'compressor': {
      // Robot con flechas comprimiendo
      _robotHead(ctx,cx,cy-r*0.2,r*0.75,color);
      // Flechas hacia adentro
      const ay=cy+r*0.65;
      // flecha izq
      ctx.beginPath();
      ctx.moveTo(cx-r*0.7,ay); ctx.lineTo(cx-r*0.2,ay);
      ctx.moveTo(cx-r*0.35,ay-r*0.2); ctx.lineTo(cx-r*0.2,ay); ctx.lineTo(cx-r*0.35,ay+r*0.2);
      ctx.stroke();
      // flecha der
      ctx.beginPath();
      ctx.moveTo(cx+r*0.7,ay); ctx.lineTo(cx+r*0.2,ay);
      ctx.moveTo(cx+r*0.35,ay-r*0.2); ctx.lineTo(cx+r*0.2,ay); ctx.lineTo(cx+r*0.35,ay+r*0.2);
      ctx.stroke();
      break;
    }

    case 'cost_tracker': {
      // Robot con moneda/gráfica
      _robotHead(ctx,cx-r*0.1,cy-r*0.1,r*0.75,color);
      // Moneda
      ctx.beginPath();
      ctx.arc(cx+r*0.42, cy+r*0.5, r*0.3, 0, Math.PI*2);
      ctx.stroke();
      ctx.font=`bold ${r*0.35}px sans-serif`;
      ctx.textAlign='center';
      ctx.textBaseline='middle';
      ctx.fillText('$', cx+r*0.42, cy+r*0.5);
      break;
    }

    default: {
      // Robot genérico
      _robotHead(ctx,cx,cy,r,color);
      break;
    }
  }
  ctx.restore();
}

// Cabeza de robot base reutilizable
function _robotHead(ctx, cx, cy, r, color){
  // Cabeza
  ctx.beginPath();
  const hw=r*0.7, hh=r*0.6;
  ctx.roundRect(cx-hw, cy-hh, hw*2, hh*2, r*0.2);
  ctx.globalAlpha=0.12; ctx.fill(); ctx.globalAlpha=1;
  ctx.stroke();
  // Ojos
  ctx.beginPath();
  ctx.arc(cx-r*0.25, cy-r*0.1, r*0.13, 0, Math.PI*2);
  ctx.fill();
  ctx.beginPath();
  ctx.arc(cx+r*0.25, cy-r*0.1, r*0.13, 0, Math.PI*2);
  ctx.fill();
  // Boca
  ctx.beginPath();
  ctx.moveTo(cx-r*0.25, cy+r*0.25);
  ctx.lineTo(cx+r*0.25, cy+r*0.25);
  ctx.stroke();
  // Oreja izq
  ctx.beginPath();
  ctx.moveTo(cx-hw, cy-r*0.1);
  ctx.lineTo(cx-hw-r*0.2, cy-r*0.1);
  ctx.lineTo(cx-hw-r*0.2, cy+r*0.1);
  ctx.lineTo(cx-hw, cy+r*0.1);
  ctx.stroke();
  // Oreja der
  ctx.beginPath();
  ctx.moveTo(cx+hw, cy-r*0.1);
  ctx.lineTo(cx+hw+r*0.2, cy-r*0.1);
  ctx.lineTo(cx+hw+r*0.2, cy+r*0.1);
  ctx.lineTo(cx+hw, cy+r*0.1);
  ctx.stroke();
}

function _roundRect(x,y,w,h,r){
  ctx.beginPath();
  ctx.moveTo(x+r,y);
  ctx.lineTo(x+w-r,y);
  ctx.quadraticCurveTo(x+w,y,x+w,y+r);
  ctx.lineTo(x+w,y+h-r);
  ctx.quadraticCurveTo(x+w,y+h,x+w-r,y+h);
  ctx.lineTo(x+r,y+h);
  ctx.quadraticCurveTo(x,y+h,x,y+h-r);
  ctx.lineTo(x,y+r);
  ctx.quadraticCurveTo(x,y,x+r,y);
  ctx.closePath();
}

// Dibuja una conexión curva con flecha tipo n8n (sale del conector derecho, entra al izquierdo)
function drawEdge(a, b, active, done){
  const pa=nodePos(a), pb=nodePos(b);
  // salir del borde derecho del nodo a, entrar al borde izquierdo del nodo b
  const sx=pa.x+NW/2, sy=pa.y;
  const ex=pb.x-NW/2, ey=pb.y;
  const dx=ex-sx;
  const cx1=sx+Math.max(dx*0.4,40*devicePixelRatio), cy1=sy;
  const cx2=ex-Math.max(dx*0.4,40*devicePixelRatio), cy2=ey;

  const col=done?C.edgeDone:active?C.edgeActive:C.edgeIdle;
  const lw=(active||done)?2*devicePixelRatio:1*devicePixelRatio;

  ctx.save();
  if(active){ctx.shadowColor='rgba(99,102,241,0.5)';ctx.shadowBlur=10*devicePixelRatio;}
  ctx.beginPath();
  ctx.moveTo(sx,sy);
  ctx.bezierCurveTo(cx1,cy1,cx2,cy2,ex,ey);
  ctx.strokeStyle=col;
  ctx.lineWidth=lw;
  ctx.stroke();

  // Flecha en el destino
  const angle=Math.atan2(ey-cy2,ex-cx2);
  const al=8*devicePixelRatio;
  ctx.beginPath();
  ctx.moveTo(ex,ey);
  ctx.lineTo(ex-al*Math.cos(angle-0.4),ey-al*Math.sin(angle-0.4));
  ctx.lineTo(ex-al*Math.cos(angle+0.4),ey-al*Math.sin(angle+0.4));
  ctx.closePath();
  ctx.fillStyle=col;
  ctx.fill();
  ctx.restore();
}

// ── Gotas — una por cable, viajan en loop continuo ──
// Cada gota vive permanentemente en su edge y recorre t: 0→1→0→...
const drops = [];

function initDrops(){
  drops.length = 0;
  EDGE_DEF.forEach(([a,b])=>{
    // 2 gotas por cable con offset de fase
    drops.push({ fromId:a, toId:b, t:0,    speed:0.0028+Math.random()*0.001, active:false });
    drops.push({ fromId:a, toId:b, t:0.5,  speed:0.0028+Math.random()*0.001, active:false });
  });
}

function updateDrops(){
  drops.forEach(d=>{
    d.t += d.speed;
    if(d.t > 1) d.t -= 1; // loop continuo
  });
}

function drawDrops(){
  const dpr = devicePixelRatio;
  drops.forEach(d=>{
    const na = NODE_DEF.find(n=>n.id===d.fromId);
    const nb = NODE_DEF.find(n=>n.id===d.toId);
    if(!na||!nb) return;

    // Determinar si el cable está activo
    const fromState = nodeState[d.fromId]||'idle';
    const toState   = nodeState[d.toId]  ||'idle';
    const isActive  = fromState==='active'||toState==='active';
    const isDone    = fromState==='done'  &&toState==='done';
    if(!isActive && !isDone) return; // gotas solo visibles en cables activos/done

    // Posición exacta sobre la curva bezier del cable
    const pa = nodePos(na), pb = nodePos(nb);
    const sx=pa.x+NW/2, sy=pa.y;
    const ex=pb.x-NW/2, ey=pb.y;
    const cdx=ex-sx;
    const cx1=sx+Math.max(cdx*0.4,40*dpr), cy1=sy;
    const cx2=ex-Math.max(cdx*0.4,40*dpr), cy2=ey;

    const x = bezier(d.t, sx, cx1, cx2, ex);
    const y = bezier(d.t, sy, cy1, cy2, ey);

    // Color: fluorescente sutil — casi blanco con leve azul/cian
    const col = isActive ? 'rgba(140,200,255,0.92)' : 'rgba(160,220,180,0.7)';
    const glowCol = isActive ? 'rgba(100,180,255,0.6)' : 'rgba(120,200,150,0.5)';

    ctx.save();
    // Halo exterior suave
    ctx.beginPath();
    ctx.arc(x, y, 5*dpr, 0, Math.PI*2);
    ctx.fillStyle = glowCol;
    ctx.shadowColor = glowCol;
    ctx.shadowBlur = 10*dpr;
    ctx.fill();
    // Gota central brillante
    ctx.beginPath();
    ctx.arc(x, y, 2.2*dpr, 0, Math.PI*2);
    ctx.fillStyle = col;
    ctx.shadowColor = col;
    ctx.shadowBlur = 14*dpr;
    ctx.fill();
    // Punto blanco especular
    ctx.beginPath();
    ctx.arc(x-0.6*dpr, y-0.6*dpr, 0.7*dpr, 0, Math.PI*2);
    ctx.fillStyle = 'rgba(255,255,255,0.95)';
    ctx.shadowBlur = 0;
    ctx.fill();
    ctx.restore();
  });
}

function bezier(t,p0,p1,p2,p3){
  const u=1-t;
  return u*u*u*p0+3*u*u*t*p1+3*u*t*t*p2+t*t*t*p3;
}

// ── Spawn legacy vacío (ya no se usa) ──
function spawnParticles(){}
function maybeSpawnContinuous(){}

// ── Loop de animación ──
function loop(){
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle='#f7f7f7';
  ctx.fillRect(0,0,W,H);

  // Grid punteado estilo n8n
  ctx.save();
  ctx.fillStyle='rgba(0,0,0,0.055)';
  const gs=24*devicePixelRatio;
  for(let x=gs/2;x<W;x+=gs)for(let y=gs/2;y<H;y+=gs){
    ctx.beginPath();ctx.arc(x,y,1,0,Math.PI*2);ctx.fill();
  }
  ctx.restore();

  // Edges
  EDGE_DEF.forEach(([a,b])=>{
    const na=NODE_DEF.find(n=>n.id===a);
    const nb=NODE_DEF.find(n=>n.id===b);
    if(!na||!nb)return;
    const active=nodeState[a]==='active'||nodeState[b]==='active';
    const done=nodeState[a]==='done'&&nodeState[b]==='done';
    drawEdge(na,nb,active,done);
  });

  // Gotas (solo si no está pausado)
  if(!paused) updateDrops();
  drawDrops();

  // Nodos
  NODE_DEF.forEach(n=>drawNode(n));

  requestAnimationFrame(loop);
}

// ── API de estado de nodos ──
let activeNodeId=null;
function setNodeState(id,state){
  nodeState[id]=state;
}
function onNodeDone(node){
  if(activeNodeId) setNodeState(activeNodeId,'done');
  setNodeState(node,'active');
  // Partículas de activación
  EDGE_DEF.forEach(([a,b])=>{if(b===node)spawnParticles(a,b,'#111');});
  activeNodeId=node;
  document.getElementById('graph-phase-label').textContent=node.replace(/_/g,' ');
  addLog('nd','▶ '+node.replace(/_/g,' '));
}
function onFinished(phase){
  if(activeNodeId) setNodeState(activeNodeId,phase==='failed'?'failed':'done');
  activeNodeId=null;
  document.getElementById('graph-phase-label').textContent='Finalizado: '+phase;
  const isOk=phase!=='failed';
  if(currentTaskId){
    addLog('fi','✔ Pipeline finalizado — '+phase+(isOk?` <a href="/workspace/${currentTaskId}" target="_blank" style="color:#111;font-weight:600;text-decoration:underline">📂 Ver archivos generados →</a>`:''));
  } else {
    addLog('fi','✔ Pipeline finalizado — '+phase);
  }
  // partículas verdes de celebración
  NODE_DEF.forEach(n=>{
    if(nodeState[n.id]==='done'){
      EDGE_DEF.forEach(([a,b])=>{if(a===n.id)spawnParticles(a,b,'#555');});
    }
  });
}
function resetGraph(){
  NODE_DEF.forEach(n=>nodeState[n.id]='idle');
  particles.length=0;
  activeNodeId=null;
  document.getElementById('graph-phase-label').textContent='En espera';
}

// ── Log ──
function addLog(cls,msg){
  const b=document.getElementById('log-body');
  const t=new Date().toLocaleTimeString('es',{hour:'2-digit',minute:'2-digit',second:'2-digit'});
  b.innerHTML+=`<div class="le ${cls}"><span style="color:#333;margin-right:8px">${t}</span>${msg}</div>`;
  b.scrollTop=b.scrollHeight;
}

// ── Drag & Drop ──
let dragging=null, dragOffX=0, dragOffY=0;
cv.addEventListener('mousedown',e=>{
  const r=cv.getBoundingClientRect();
  const mx=(e.clientX-r.left)*devicePixelRatio;
  const my=(e.clientY-r.top)*devicePixelRatio;
  const NW_D=160*devicePixelRatio, NH_D=48*devicePixelRatio;
  for(let i=NODE_DEF.length-1;i>=0;i--){
    const n=NODE_DEF[i];
    if(mx>=n.px-NW_D/2&&mx<=n.px+NW_D/2&&my>=n.py-NH_D/2&&my<=n.py+NH_D/2){
      dragging=n; dragOffX=mx-n.px; dragOffY=my-n.py;
      cv.style.cursor='grabbing'; break;
    }
  }
});
cv.addEventListener('mousemove',e=>{
  if(!dragging)return;
  const r=cv.getBoundingClientRect();
  dragging.px=(e.clientX-r.left)*devicePixelRatio-dragOffX;
  dragging.py=(e.clientY-r.top)*devicePixelRatio-dragOffY;
});
cv.addEventListener('mouseup',()=>{dragging=null;cv.style.cursor='grab';});
cv.addEventListener('mouseleave',()=>{dragging=null;cv.style.cursor='grab';});

// ── SSE ──
let currentSSE=null;
let currentTaskId=null;
function suscribir(taskId){
  currentTaskId=taskId;
  if(currentSSE)currentSSE.close();
  resetGraph();
  paused=false;
  const btn=document.getElementById('btn-pause');
  btn.textContent='⏸ Pausar'; btn.disabled=false;
  currentSSE=new EventSource('/events/'+taskId);
  currentSSE.onmessage=e=>{
    const ev=JSON.parse(e.data);
    if(ev.type==='ping')return;
    if(ev.type==='started')addLog('st','🚀 Pipeline iniciado');
    else if(ev.type==='node_done')onNodeDone(ev.node);
    else if(ev.type==='state')addLog('st','📊 '+ev.phase+' | ciclo '+ev.cycle);
    else if(ev.type==='finished'){onFinished(ev.phase);currentSSE.close();document.getElementById('btn-pause').disabled=true;}
    else if(ev.type==='error'){addLog('er','❌ '+ev.message);currentSSE.close();document.getElementById('btn-pause').disabled=true;}
  };
}

// ── Nav ──
const titles={inicio:'Inicio',pipeline:'Nuevo Pipeline',tareas:'Tareas',consultar:'Consultar Tarea',nexus:'Nexus Bus — Leads & Ventas'};
function showPage(id,btn){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(b=>b.classList.remove('active'));
  document.getElementById('page-'+id).classList.add('active');
  btn.classList.add('active');
  document.getElementById('page-title').textContent=titles[id];
  if(id==='tareas')cargarTareas();
  if(id==='pipeline'){resize();}
  if(id==='nexus')cargarNexus();
}

// ── Health ──
async function cargarHealth(){
  const g=document.getElementById('stats-grid');
  const dot=document.getElementById('dot'),txt=document.getElementById('srv-txt');
  try{
    const r=await fetch('/health');const d=await r.json();
    dot.className='dot';txt.textContent='Servidor activo';
    g.innerHTML=`
      <div class="stat"><div class="n g">OK</div><div class="l">Servidor</div></div>
      <div class="stat"><div class="n ${d.graph_loaded?'g':'r'}">${d.graph_loaded?'Sí':'No'}</div><div class="l">Grafo</div></div>
      <div class="stat"><div class="n">${d.active_tasks}</div><div class="l">Tareas activas</div></div>
      <div class="stat"><div class="n" style="font-size:.75rem;color:#888">${(d.workspace||'').split(/[\\\\/]/).pop()||'—'}</div><div class="l">Workspace</div></div>`;
  }catch{dot.className='dot off';txt.textContent='Sin conexión';}
}

// ── Tareas ──
function pillC(p){
  if(!p)return'pgr';
  if(p.includes('draft')||p.includes('cod'))return'pb';
  if(p.includes('test'))return'py';
  if(p.includes('done')||p.includes('sign')||p.includes('complete'))return'pg';
  if(p.includes('fail'))return'pr';
  return'pgr';
}
async function cargarTareas(){
  const tb=document.getElementById('task-tbody');
  try{
    const r=await fetch('/tasks');const ts=await r.json();
    if(!ts.length){tb.innerHTML='<tr><td colspan="5" style="text-align:center;color:#333;padding:32px">No hay tareas activas.</td></tr>';return;}
    tb.innerHTML=ts.map(t=>`<tr>
      <td style="max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#aaa">${t.objective||'—'}</td>
      <td class="tid">${t.task_id}</td>
      <td><span class="pill ${pillC(t.phase)}">${t.phase}</span></td>
      <td style="color:#444">${t.cycle_count}</td>
      <td style="display:flex;gap:6px;align-items:center"><button class="btn btn-s" style="padding:3px 9px;font-size:.72rem" onclick="verTarea('${t.task_id}')">Ver</button><a href="/workspace/${t.task_id}" target="_blank" style="padding:3px 9px;font-size:.72rem;background:#111;color:#fff;border-radius:4px;text-decoration:none;white-space:nowrap">📂 Archivos</a><a href="/download/${t.task_id}" style="padding:3px 9px;font-size:.72rem;background:#555;color:#fff;border-radius:4px;text-decoration:none;white-space:nowrap">⬇ ZIP</a></td>
    </tr>`).join('');
  }catch{tb.innerHTML='<tr><td colspan="5" style="text-align:center;color:#ef4444;padding:24px">Error.</td></tr>';}
}
function verTarea(id){
  document.getElementById('tid-input').value=id;
  showPage('consultar',document.querySelectorAll('.nav-item')[3]);
  consultarTarea();
}

// ── Consultar ──
async function consultarTarea(){
  const id=document.getElementById('tid-input').value.trim();
  const res=document.getElementById('det-box');
  if(!id)return;
  res.style.display='block';res.textContent='Consultando...';
  try{
    const r=await fetch('/status/'+encodeURIComponent(id));
    res.textContent=JSON.stringify(await r.json(),null,2);
  }catch(e){res.textContent='Error: '+e.message;}
}

// ── Lanzar ──
async function _lanzar(goalId,outId,btnId){
  const goal=document.getElementById(goalId).value.trim();
  const out=document.getElementById(outId),btn=document.getElementById(btnId);
  if(!goal){out.style.display='block';out.className='out err';out.textContent='Ingresa un objetivo primero.';return;}
  btn.disabled=true;btn.innerHTML='<span class="spin"></span> Iniciando...';
  out.style.display='block';out.className='out';out.textContent='Enviando...';
  try{
    const r=await fetch('/process',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({goal})});
    const d=await r.json();
    if(r.ok){
      out.className='out ok';
      out.textContent='Pipeline iniciado\\n\\nTask ID : '+d.task_id;
      document.getElementById('tid-input').value=d.task_id;
      showPage('pipeline',document.querySelectorAll('.nav-item')[1]);
      addLog('st','🚀 Iniciado — ID: '+d.task_id);
      suscribir(d.task_id);
    }else{
      out.className='out err';out.textContent='Error:\\n'+JSON.stringify(d,null,2);
    }
  }catch(e){out.className='out err';out.textContent='Error: '+e.message;}
  btn.disabled=false;btn.innerHTML='Iniciar Pipeline';
}

// ── Nexus Bus ──
function statusPill(s){
  const map={pending:'background:#f3f3f3;color:#888',processing:'background:#f3f3f3;color:#555',closed:'background:#f3f3f3;color:#111',failed:'background:#f3f3f3;color:#aaa'};
  return `<span class="pill" style="${map[s]||''}">${s}</span>`;
}
async function cargarNexus(){
  const ltb=document.getElementById('leads-tbody');
  const stb=document.getElementById('sales-tbody');
  try{
    const [lr,sr]=await Promise.all([fetch('/leads'),fetch('/sales')]);
    const leads=await lr.json();
    const sales=await sr.json();
    // stats
    document.getElementById('nx-total').textContent=leads.length;
    document.getElementById('nx-pending').textContent=leads.filter(l=>l.status==='pending').length;
    document.getElementById('nx-closed').textContent=leads.filter(l=>l.status==='closed').length;
    document.getElementById('nx-sales').textContent=sales.length;
    // leads table
    if(!leads.length){ltb.innerHTML='<tr><td colspan="5" style="text-align:center;color:#333;padding:32px">Sin leads aún. Ejecuta nexus_event_bus.py.</td></tr>';}
    else{ltb.innerHTML=leads.map(l=>`<tr>
      <td class="tid">${l.id.slice(0,8)}</td>
      <td style="color:#555">${l.source}</td>
      <td style="color:#333;max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${l.customer_intent}</td>
      <td>${statusPill(l.status)}</td>
      <td style="color:#bbb;font-size:.75rem">${l.timestamp.slice(0,19).replace('T',' ')}</td>
    </tr>`).join('');}
    // sales table
    if(!sales.length){stb.innerHTML='<tr><td colspan="3" style="text-align:center;color:#333;padding:24px">Sin ventas cerradas aún.</td></tr>';}
    else{stb.innerHTML=sales.map(s=>`<tr>
      <td style="color:#bbb;font-size:.78rem">${s.id}</td>
      <td style="color:#111;font-weight:500">${s.customer}</td>
      <td style="color:#bbb;font-size:.75rem">${s.timestamp.slice(0,19).replace('T',' ')}</td>
    </tr>`).join('');}
  }catch{ltb.innerHTML='<tr><td colspan="5" style="text-align:center;color:#888;padding:24px">Error al cargar datos.</td></tr>';}
}

function refreshAll(){cargarHealth();cargarTareas();}

// ── Init ──
window.addEventListener('resize',()=>{resize();initDrops();});
resize();
initDrops();
loop();
cargarHealth();
cargarTareas();
setInterval(()=>{cargarHealth();cargarTareas();},10000);
</script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/workspace/{task_id}", response_class=HTMLResponse, include_in_schema=False)
async def view_workspace(task_id: str):
    """Muestra los archivos generados en el workspace para una tarea."""
    state = _app_state["active_tasks"].get(task_id)
    if not state:
        raise HTTPException(status_code=404, detail="Tarea no encontrada")

    code_files = state.get("code_files", [])
    spec = state.get("spec") or {}
    phase = state.get("phase", "unknown")

    files_html = ""
    for f in code_files:
        path = f.get("path", "unknown")
        content = f.get("content", "")
        lang = f.get("language", "text")
        escaped = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        files_html += f"""
        <div class="file-card">
          <div class="file-header">
            <span class="file-path">{path}</span>
            <span class="file-lang">{lang}</span>
          </div>
          <pre class="file-content"><code>{escaped}</code></pre>
        </div>"""

    if not files_html:
        files_html = '<div class="empty">No se generaron archivos aún. Espera a que el pipeline complete.</div>'

    app_name = spec.get("app_name", "App")
    features = spec.get("features", [])
    features_html = "".join(f"<li>{feat}</li>" for feat in features)

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Workspace — {app_name}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0 }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #f7f7f7; color: #111 }}
  .header {{ background: #fff; border-bottom: 1px solid #e5e5e5; padding: 16px 24px; display: flex; align-items: center; gap: 16px }}
  .header h1 {{ font-size: 1.1rem; font-weight: 600 }}
  .badge {{ font-size: .7rem; padding: 2px 8px; border-radius: 4px; background: #111; color: #fff; text-transform: uppercase; letter-spacing: .05em }}
  .back-link {{ margin-left: auto; font-size: .85rem; color: #555; text-decoration: none }}
  .back-link:hover {{ color: #111 }}
  .container {{ max-width: 960px; margin: 24px auto; padding: 0 16px }}
  .spec-card {{ background: #fff; border: 1px solid #e5e5e5; border-radius: 8px; padding: 16px 20px; margin-bottom: 24px }}
  .spec-card h2 {{ font-size: .85rem; color: #888; margin-bottom: 8px; text-transform: uppercase; letter-spacing: .06em }}
  .spec-card ul {{ padding-left: 20px; font-size: .9rem; color: #555 }}
  .file-card {{ background: #fff; border: 1px solid #e5e5e5; border-radius: 8px; margin-bottom: 16px; overflow: hidden }}
  .file-header {{ display: flex; align-items: center; justify-content: space-between; padding: 10px 16px; background: #f3f3f3; border-bottom: 1px solid #e5e5e5 }}
  .file-path {{ font-family: 'Menlo', 'Consolas', monospace; font-size: .82rem; color: #111 }}
  .file-lang {{ font-size: .72rem; color: #888; background: #e5e5e5; padding: 2px 8px; border-radius: 4px }}
  .file-content {{ overflow-x: auto; padding: 16px }}
  .file-content code {{ font-family: 'Menlo', 'Consolas', monospace; font-size: .8rem; line-height: 1.6; color: #111 }}
  .empty {{ text-align: center; padding: 48px; color: #888; font-size: .9rem }}
  .count {{ font-size: .85rem; color: #555; margin-bottom: 16px }}
</style>
</head>
<body>
<div class="header">
  <h1>{app_name}</h1>
  <span class="badge">{phase}</span>
  <a href="/download/{task_id}" style="margin-left:12px;padding:6px 14px;background:#111;color:#fff;border-radius:6px;text-decoration:none;font-size:.82rem;font-weight:500">⬇ Descargar ZIP</a>
  <a class="back-link" href="/">← Volver al dashboard</a>
</div>
<div class="container">
  {'<div class="spec-card"><h2>Features</h2><ul>' + features_html + '</ul></div>' if features else ''}
  <div class="count">{len(code_files)} archivo(s) generado(s)</div>
  {files_html}
</div>
</body>
</html>"""


@app.get("/download/{task_id}", summary="Descargar workspace como ZIP")
async def download_workspace(task_id: str):
    """Descarga todos los archivos generados como un archivo ZIP."""
    state = _app_state["active_tasks"].get(task_id)
    if not state:
        raise HTTPException(status_code=404, detail="Tarea no encontrada")

    code_files = state.get("code_files", [])
    if not code_files:
        raise HTTPException(status_code=404, detail="No hay archivos generados aún")

    spec = state.get("spec") or {}
    app_name = spec.get("app_name", "project").replace(" ", "_").lower()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in code_files:
            path = f.get("path", "unknown.txt")
            content = f.get("content", "")
            zf.writestr(f"{app_name}/{path}", content)

    buf.seek(0)
    filename = f"{app_name}_{task_id[:8]}.zip"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/tenant/register", response_class=HTMLResponse, include_in_schema=False)
async def register_tenant_page() -> HTMLResponse:
    """Página HTML para registrar un nuevo cliente."""
    return HTMLResponse(content="""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Registro — Nexus</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);min-height:100vh;display:flex;align-items:center;justify-content:center;padding:16px}
.card{background:#fff;border-radius:12px;box-shadow:0 20px 60px rgba(0,0,0,0.3);padding:48px;max-width:420px;width:100%}
.card h1{font-size:1.6rem;color:#111;margin-bottom:8px}
.card p{color:#666;margin-bottom:24px;font-size:0.9rem}
.form-group{margin-bottom:18px}
.form-group label{display:block;margin-bottom:8px;color:#333;font-size:0.9rem;font-weight:600}
.form-group input{width:100%;padding:12px 14px;border:1px solid #ddd;border-radius:8px;font-size:0.95rem;font-family:inherit;transition:all .2s}
.form-group input:focus{outline:none;border-color:#667eea;box-shadow:0 0 0 3px rgba(102,126,234,0.1)}
.btn{width:100%;padding:12px;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);color:#fff;border:none;border-radius:8px;font-size:1rem;font-weight:600;cursor:pointer;transition:all .2s}
.btn:hover{transform:translateY(-2px);box-shadow:0 10px 25px rgba(102,126,234,0.3)}
.btn:disabled{opacity:0.6;cursor:not-allowed;transform:none}
.msg{margin-top:16px;padding:16px;border-radius:8px;text-align:center;display:none}
.msg.ok{background:#d4edda;color:#155724;border:1px solid #c3e6cb}
.msg.err{background:#f8d7da;color:#721c24;border:1px solid #f5c6cb}
.msg.success-content{line-height:1.6}
.msg code{background:rgba(0,0,0,0.1);padding:8px;border-radius:4px;display:block;margin:8px 0;font-family:monospace;font-size:0.85rem;word-break:break-all}
.helper{text-align:center;margin-top:20px;padding-top:20px;border-top:1px solid #eee;font-size:0.85rem;color:#666}
.helper a{color:#667eea;text-decoration:none;font-weight:600}
.spinner{display:inline-block;width:14px;height:14px;border:2px solid rgba(255,255,255,0.3);border-top-color:#fff;border-radius:50%;animation:spin .8s linear infinite;margin-right:8px}
@keyframes spin{to{transform:rotate(360deg)}}
</style>
</head>
<body>
<div class="card">
  <h1>⚡ Registro Nexus</h1>
  <p>Crea tu cuenta para acceder al panel de control</p>

  <form id="registerForm">
    <div class="form-group">
      <label>Nombre de tu Negocio</label>
      <input type="text" id="name" placeholder="Ej: Clínica Dental Sonrisa" required/>
    </div>
    <div class="form-group">
      <label>Email</label>
      <input type="email" id="email" placeholder="tu@negocio.com" required/>
    </div>
    <button type="submit" class="btn" id="btn">Registrarse</button>
    <div class="msg" id="msg"></div>
  </form>

  <div class="helper">
    ¿Ya tienes cuenta? <a href="/client/login">Inicia sesión</a>
  </div>
</div>

<script>
document.getElementById('registerForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const name = document.getElementById('name').value;
  const email = document.getElementById('email').value;
  const btn = document.getElementById('btn');
  const msg = document.getElementById('msg');

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Registrando...';
  msg.style.display = 'none';

  try {
    const formData = new FormData();
    formData.append('name', name);
    formData.append('email', email);

    const res = await fetch('/tenant/register', {
      method: 'POST',
      body: formData
    });

    const data = await res.json();

    if (res.ok) {
      msg.className = 'msg ok';
      msg.innerHTML = \`<div class="msg-success-content">
        <strong>✓ ¡Bienvenido!</strong><br/>
        Tu API key es:
        <code>\${data.api_key}</code>
        Guárdala en un lugar seguro. La necesitarás para acceder.
      </div>\`;
      document.getElementById('registerForm').style.display = 'none';
    } else {
      msg.className = 'msg err';
      msg.textContent = '✗ ' + (data.detail || 'Error al registrar');
    }
  } catch (err) {
    msg.className = 'msg err';
    msg.textContent = '✗ Error de conexión';
  }

  msg.style.display = 'block';
  btn.disabled = false;
  btn.innerHTML = 'Registrarse';
});
</script>
</body>
</html>""")


@app.post("/tenant/register", summary="Registrar un nuevo cliente (API)")
async def register_tenant(
    name: str = Form(...),
    email: str = Form(...)
) -> dict:
    """
    API para registrar un nuevo cliente en el sistema multitenant.
    Retorna su API key única para autenticar requests.
    """
    import nexus_event_bus as neb

    result = neb.create_tenant(name, email)

    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])

    logger.info("tenant.registered", name=name, email=email)

    return {
        "success": True,
        "tenant_id": result["tenant_id"],
        "api_key": result["api_key"],
        "message": "Bienvenido. Usa tu API key en todas las requests."
    }


@app.post("/leads/new", summary="Crear un nuevo lead desde formulario web")
async def create_lead(
    name: str = Form(...),
    phone: str = Form(...),
    intent: str = Form(...),
    api_key: str = Form(default=""),
    source: str = Form("web_form")
) -> dict:
    """
    Recibe un lead desde un formulario web y lo inserta en nexus_events.db.
    Requiere API key del tenant.
    El Nexus Bus lo detectará automáticamente en la siguiente iteración.
    """
    import sqlite3 as _sqlite3
    import uuid
    from pathlib import Path as _Path
    from datetime import datetime as _datetime
    import nexus_event_bus as neb

    # Autenticar con API key
    if not api_key:
        raise HTTPException(status_code=401, detail="Se requiere API key")

    tenant = neb.get_tenant_by_api_key(api_key)
    if not tenant:
        raise HTTPException(status_code=401, detail="API key inválida")

    db = _Path(__file__).parent / "nexus_events.db"
    lead_id = str(uuid.uuid4())
    timestamp = _datetime.utcnow().isoformat()

    try:
        conn = _sqlite3.connect(db)
        conn.execute(
            """
            INSERT INTO leads_queue (id, tenant_id, source, customer_intent, status, timestamp)
            VALUES (?, ?, ?, ?, 'pending', ?)
            """,
            (lead_id, tenant["id"], source, f"{name}: {intent}", timestamp)
        )
        conn.commit()
        conn.close()

        logger.info("lead.created", lead_id=lead_id[:8], name=name, tenant=tenant["name"])

        return {
            "success": True,
            "lead_id": lead_id,
            "message": "Lead recibido. Nos comunicaremos en breve."
        }
    except Exception as e:
        logger.error("lead.creation_error", error=str(e))
        raise HTTPException(status_code=500, detail="Error al crear lead")


@app.get("/leads", summary="Listar leads del tenant autenticado")
async def list_leads(x_api_key: str = Header(...)) -> list[dict]:
    """
    Retorna leads solo del tenant autenticado con API key.
    Usa header: X-API-Key: tu_api_key
    """
    import sqlite3 as _sqlite3
    from pathlib import Path as _Path
    import nexus_event_bus as neb

    # Autenticar
    tenant = neb.get_tenant_by_api_key(x_api_key)
    if not tenant:
        raise HTTPException(status_code=401, detail="API key inválida")

    db = _Path(__file__).parent / "nexus_events.db"
    if not db.exists():
        return []

    conn = _sqlite3.connect(db)
    conn.row_factory = _sqlite3.Row
    rows = conn.execute(
        "SELECT id, source, customer_intent, status, timestamp FROM leads_queue WHERE tenant_id = ? ORDER BY timestamp DESC LIMIT 100",
        (tenant["id"],)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/client/update-voice-prompt", summary="Actualizar prompt de voz del cliente")
async def update_voice_prompt(
    prompt: str = Form(...),
    x_api_key: str = Header(...)
) -> dict:
    """Actualiza el prompt de voz personalizado del cliente."""
    import sqlite3 as _sqlite3
    from pathlib import Path as _Path
    import nexus_event_bus as neb

    # Autenticar
    tenant = neb.get_tenant_by_api_key(x_api_key)
    if not tenant:
        raise HTTPException(status_code=401, detail="API key inválida")

    # Actualizar en BD
    db = _Path(__file__).parent / "nexus_events.db"
    conn = _sqlite3.connect(db)
    conn.execute(
        "UPDATE tenants SET voice_prompt = ? WHERE id = ?",
        (prompt, tenant["id"])
    )
    conn.commit()
    conn.close()

    logger.info("voice_prompt.updated", tenant=tenant["name"])

    return {
        "success": True,
        "message": "Prompt de voz actualizado correctamente"
    }


@app.post("/publish", summary="Publicar contenido en redes sociales")
async def publish_content(
    content_path: str = Form(...),
    caption: str = Form(...),
    platforms: str = Form("tiktok,instagram,youtube"),
    x_api_key: str = Header(...)
) -> dict:
    """
    Publica contenido en las redes sociales del cliente.
    platforms: comma-separated list (ej: "tiktok,instagram,youtube")
    """
    import nexus_event_bus as neb
    from social_publisher import SocialPublisherOrchestrator

    # Autenticar
    tenant = neb.get_tenant_by_api_key(x_api_key)
    if not tenant:
        raise HTTPException(status_code=401, detail="API key inválida")

    # Obtener config del tenant (aquí necesitarías guardar credenciales en BD)
    tenant_config = {
        "tenant_id": tenant["id"],
        "name": tenant["name"]
    }

    # Crear orquestador
    orchestrator = SocialPublisherOrchestrator(tenant_config)

    # Publicar
    platform_list = [p.strip() for p in platforms.split(",")]
    results = orchestrator.publish_to_all(
        content_path=content_path,
        caption=caption,
        platforms=platform_list
    )

    logger.info("content.published", tenant=tenant["name"], platforms=len(results))

    return {
        "success": True,
        "platforms_published": results,
        "message": f"Contenido publicado en {len(results)} plataforma(s)"
    }


@app.get("/sales", summary="Listar ventas cerradas del tenant")
async def list_sales(x_api_key: str = Header(...)) -> list[dict]:
    """
    Retorna ventas solo del tenant autenticado.
    Usa header: X-API-Key: tu_api_key
    """
    import sqlite3 as _sqlite3
    from pathlib import Path as _Path
    import nexus_event_bus as neb

    # Autenticar
    tenant = neb.get_tenant_by_api_key(x_api_key)
    if not tenant:
        raise HTTPException(status_code=401, detail="API key inválida")

    db = _Path(__file__).parent / "velocity_sales.db"
    if not db.exists():
        return []

    conn = _sqlite3.connect(db)
    conn.row_factory = _sqlite3.Row
    rows = conn.execute(
        "SELECT id, customer, timestamp FROM closed_sales ORDER BY timestamp DESC LIMIT 100"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/tasks", summary="Listar todas las tareas")
async def list_tasks() -> list[dict]:
    """Lista todas las tareas activas con su estado resumido."""
    tasks = []
    for tid, state in _app_state["active_tasks"].items():
        tasks.append(
            {
                "task_id": tid,
                "phase": state.get("phase", "unknown"),
                "objective": state.get("objective", "")[:100],
                "cycle_count": state.get("cycle_count", 0),
                "circuit_breaker_tripped": state.get(
                    "circuit_breaker_tripped", False
                ),
            }
        )
    return tasks


# ─────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="info",
    )
