# 🚀 Antigravity v0.1

**Fábrica de Software Autónoma** — Zero Human Intervention.

## Quick Start

```bash
# 1. Entorno virtual
python -m venv venv
venv\Scripts\activate

# 2. Dependencias
pip install -r requirements.txt

# 3. Configurar Groq API key en .env
# 4. Arrancar
python main.py
```

## Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| POST | /process | Inicia pipeline: `{"goal": "..."}` |
| GET | /status/{id} | Estado de tarea |
| GET | /tasks | Lista tareas |
| GET | /health | Health check |
| GET | /docs | Swagger UI |

## Estructura

```
antigravity/
├── main.py                    # FastAPI server
├── config.py                  # Settings (Pydantic)
├── core/
│   ├── graph/
│   │   ├── state.py           # AntigravityState
│   │   ├── protocol_tree.py   # LangGraph StateGraph
│   │   ├── nodes.py           # Nodos (Router, Dev, QA...)
│   │   └── circuit_breaker.py # Freno de emergencia
│   ├── llm/
│   │   └── providers.py       # Clientes Groq (7B + 70B)
│   └── memory/
│       └── vector_store.py    # ChromaDB (RAG local)
├── workspace/                 # Código generado
└── data/                      # ChromaDB + checkpoints
```

## Protocol Tree

```
Dev genera código → QA revisa
 ├─ Aprobado → Testing → Build → Sign → COMPLETE
 ├─ Necesita cambios (x1, x2, x3) → Dev corrige
 └─ 3 rechazos → ESCALACIÓN a Architect
      ├─ Architect re-diseña → Dev re-implementa
      └─ 2 escalaciones → CIRCUIT BREAKER → FAILED
```

## Circuit Breaker (4 reglas)

| Regla | Threshold | Descripción |
|-------|-----------|-------------|
| Token Budget | 2,000,000 | Consumo excesivo de tokens |
| Timeout | 2 horas | Pipeline demasiado lento |
| Phase Exhaustion | rounds x escalations | Fase repetida sin éxito |
| Docker Runaway | 50 ejecuciones | Loop de compilación |

## Modelos

| Rol | Modelo Groq | Uso |
|-----|-------------|-----|
| Router | llama-3.1-8b-instant | Decisiones de fase |
| Coder | llama-3.3-70b-versatile | Código y razonamiento |
| Summarizer | llama-3.1-8b-instant | Compresión de contexto |
