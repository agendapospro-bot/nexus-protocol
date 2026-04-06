"""
nexus_event_bus.py — Protocolo Nexus 1000%
Puente de comunicación asíncrona entre PyVideoFactory (Tráfico) y Nexus Closer (Ventas).
Patrón: Cola de Mensajes / Event Bus sobre SQLite (optimizado para 8GB RAM).
"""

import sqlite3
import time
import uuid
import logging
import threading
from contextlib import contextmanager
import datetime
from datetime import datetime
from pathlib import Path

# ─────────────────────────────────────────────
# Importación defensiva del Nexus Closer
# ─────────────────────────────────────────────

try:
    import nexus_closer
    CLOSER_AVAILABLE = True
    print("[INFO] nexus_closer.py cargado correctamente. Modo: PRODUCCIÓN.")
except ImportError:
    CLOSER_AVAILABLE = False
    print("[WARNING] nexus_closer.py no encontrado. Modo: SIMULADO.")

# ─────────────────────────────────────────────
# Configuración
# ─────────────────────────────────────────────

DB_PATH = Path(__file__).parent / "nexus_events.db"
POLL_INTERVAL_SECONDS = 5
DB_TIMEOUT_SECONDS = 10  # Timeout para manejar bloqueos SQLite

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("NexusEventBus")

# ─────────────────────────────────────────────
# Gestión de conexión (resiliente a bloqueos)
# ─────────────────────────────────────────────

@contextmanager
def get_db():
    """
    Context manager que abre y cierra la conexión SQLite de forma segura.
    Usa WAL mode para permitir lecturas concurrentes sin bloqueos.
    """
    conn = sqlite3.connect(
        DB_PATH,
        timeout=DB_TIMEOUT_SECONDS,
        check_same_thread=False,
        isolation_level=None,  # autocommit desactivado; manejamos transacciones manualmente
    )
    conn.row_factory = sqlite3.Row
    try:
        # WAL = Write-Ahead Logging: reduce bloqueos en escritura concurrente
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        yield conn
    except sqlite3.OperationalError as e:
        log.error("Error operacional en DB: %s", e)
        raise
    finally:
        conn.close()


# ─────────────────────────────────────────────
# 1. El Buzón — Inicialización de la BD
# ─────────────────────────────────────────────

def init_database() -> None:
    """Crea la base de datos y todas las tablas necesarias."""
    with get_db() as conn:
        # Tabla de tenants (clientes)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tenants (
                id          TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                email       TEXT UNIQUE NOT NULL,
                api_key     TEXT UNIQUE NOT NULL,
                voice_prompt TEXT NOT NULL DEFAULT 'Soy un vendedor profesional',
                created_at  TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_tenant_api_key ON tenants (api_key)
        """)

        # Tabla de leads con tenant_id
        conn.execute("""
            CREATE TABLE IF NOT EXISTS leads_queue (
                id          TEXT PRIMARY KEY,
                tenant_id   TEXT NOT NULL,
                source      TEXT NOT NULL,
                customer_intent TEXT NOT NULL,
                status      TEXT NOT NULL DEFAULT 'pending',
                timestamp   TEXT NOT NULL,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_tenant_status ON leads_queue (tenant_id, status)
        """)

    log.info("Base de datos inicializada: %s", DB_PATH)


# ─────────────────────────────────────────────
# 2. El Publicador — Simulador de leads entrantes
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# Gestión de Tenants (Clientes)
# ─────────────────────────────────────────────

def create_tenant(name: str, email: str, voice_prompt: str = "") -> dict:
    """Crea un nuevo tenant (cliente) y retorna su API key."""
    import secrets

    tenant_id = str(uuid.uuid4())
    api_key = secrets.token_urlsafe(32)
    timestamp = datetime.utcnow().isoformat()
    prompt = voice_prompt or "Soy un vendedor profesional de alta conversión"

    with get_db() as conn:
        try:
            conn.execute("BEGIN")
            conn.execute(
                """
                INSERT INTO tenants (id, name, email, api_key, voice_prompt, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (tenant_id, name, email, api_key, prompt, timestamp)
            )
            conn.execute("COMMIT")
        except sqlite3.IntegrityError:
            log.error("[TENANT] Email ya existe: %s", email)
            return {"error": "Email ya registrado"}

    log.info("[TENANT] Nuevo cliente creado: %s | API Key: %s", name, api_key[:8])
    return {
        "tenant_id": tenant_id,
        "name": name,
        "email": email,
        "api_key": api_key,
        "voice_prompt": prompt
    }


def get_tenant_by_api_key(api_key: str) -> dict | None:
    """Obtiene los datos del tenant por su API key."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, name, email, voice_prompt FROM tenants WHERE api_key = ?",
            (api_key,)
        ).fetchone()
    return dict(row) if row else None


SAMPLE_INTENTS = [
    "Quiero comprar el paquete de $500",
    "Me interesa el plan premium de automatización",
    "Vi el video y quiero más información sobre el curso de $997",
    "Necesito el paquete completo de PyVideoFactory",
    "¿Tienen financiamiento para el paquete de $1500?",
]

def simulate_incoming_lead(
    tenant_id: str,
    intent: str | None = None,
    source: str = "PyVideoFactory",
) -> str:
    """
    Publicador: inserta un lead simulado en la cola con status 'pending'.
    Retorna el ID del lead creado.
    """
    import random

    lead_id = str(uuid.uuid4())
    selected_intent = intent or random.choice(SAMPLE_INTENTS)
    timestamp = datetime.utcnow().isoformat()

    with get_db() as conn:
        conn.execute("BEGIN")
        conn.execute(
            """
            INSERT INTO leads_queue (id, tenant_id, source, customer_intent, status, timestamp)
            VALUES (?, ?, ?, ?, 'pending', ?)
            """,
            (lead_id, tenant_id, source, selected_intent, timestamp),
        )
        conn.execute("COMMIT")

    log.info(
        "[PUBLICADOR] Lead publicado → id=%s | intent='%s'",
        lead_id[:8],
        selected_intent,
    )
    return lead_id


# ─────────────────────────────────────────────
# 3. Integración con Nexus Closer (Agente de Ventas)
# ─────────────────────────────────────────────

def invoke_nexus_closer(lead: sqlite3.Row) -> bool:
    """
    Invoca el agente de ventas multimodal (nexus_closer.main()).
    Si no está disponible, opera en modo simulado.
    Retorna True si el lead fue procesado (venta o seguimiento).
    """
    log.info(
        "[NEXUS CLOSER] Despertando vendedor para lead %s | intent='%s'",
        lead["id"][:8],
        lead["customer_intent"],
    )

    if CLOSER_AVAILABLE:
        try:
            result = nexus_closer.main(customer_intent=lead["customer_intent"])
            log.info(
                "[NEXUS CLOSER] Llamada finalizada → status=%s | cliente=%s",
                result.get("status"),
                result.get("customer_name"),
            )
            return True
        except Exception as e:
            log.error("[NEXUS CLOSER] Error durante la llamada de ventas: %s", e, exc_info=True)
            return False
    else:
        # Modo simulado: el bus sigue funcionando sin el módulo de ventas
        log.info("[NEXUS CLOSER] [SIMULADO] Llamada de ventas ejecutada para lead %s.", lead["id"][:8])
        time.sleep(1)
        return True


# ─────────────────────────────────────────────
# 4. El Consumidor — Loop de fondo
# ─────────────────────────────────────────────

def _fetch_pending_leads(conn: sqlite3.Connection, tenant_id: str | None = None) -> list[sqlite3.Row]:
    """
    Obtiene hasta 5 leads pendientes.
    Si tenant_id es None, obtiene de todos los tenants.
    """
    if tenant_id:
        query = "SELECT * FROM leads_queue WHERE status = 'pending' AND tenant_id = ? ORDER BY timestamp ASC LIMIT 5"
        cursor = conn.execute(query, (tenant_id,))
    else:
        query = "SELECT * FROM leads_queue WHERE status = 'pending' ORDER BY timestamp ASC LIMIT 5"
        cursor = conn.execute(query)
    return cursor.fetchall()


def _update_lead_status(conn: sqlite3.Connection, lead_id: str, status: str) -> None:
    """Actualiza el status de un lead de forma atómica."""
    conn.execute("BEGIN IMMEDIATE")
    conn.execute(
        "UPDATE leads_queue SET status = ? WHERE id = ?",
        (status, lead_id),
    )
    conn.execute("COMMIT")


def process_single_lead(lead: sqlite3.Row) -> None:
    """Procesa un lead individual: pending → processing → closed/failed."""
    lead_id = lead["id"]
    log.info(
        "[CONSUMIDOR] Lead detectado → id=%s | source=%s | intent='%s'",
        lead_id[:8],
        lead["source"],
        lead["customer_intent"],
    )

    # Marcar como 'processing' antes de invocar el agente
    try:
        with get_db() as conn:
            _update_lead_status(conn, lead_id, "processing")
    except sqlite3.OperationalError as e:
        log.error("[CONSUMIDOR] No se pudo marcar lead %s como processing: %s", lead_id[:8], e)
        return

    # Invocar el agente de ventas
    success = invoke_nexus_closer(lead)

    # Marcar como 'closed' o 'failed' según resultado
    final_status = "closed" if success else "failed"
    try:
        with get_db() as conn:
            _update_lead_status(conn, lead_id, final_status)
        log.info(
            "[CONSUMIDOR] Lead %s → status final: '%s'",
            lead_id[:8],
            final_status,
        )
    except sqlite3.OperationalError as e:
        log.error(
            "[CONSUMIDOR] No se pudo actualizar status final del lead %s: %s",
            lead_id[:8],
            e,
        )


def consume_queue(stop_event: threading.Event | None = None) -> None:
    """
    Bucle infinito que consulta la cola cada POLL_INTERVAL_SECONDS.
    Acepta un threading.Event para detención limpia en tests o señales del sistema.
    """
    log.info("[CONSUMIDOR] Loop iniciado. Polling cada %ds.", POLL_INTERVAL_SECONDS)

    while not (stop_event and stop_event.is_set()):
        try:
            with get_db() as conn:
                pending = _fetch_pending_leads(conn)

            if not pending:
                log.debug("[CONSUMIDOR] Cola vacía. Esperando...")
            else:
                log.info("[CONSUMIDOR] %d lead(s) pendiente(s) encontrado(s).", len(pending))
                for lead in pending:
                    process_single_lead(lead)

        except sqlite3.OperationalError as e:
            log.warning("[CONSUMIDOR] DB bloqueada o inaccesible: %s. Reintentando...", e)
        except Exception as e:
            log.error("[CONSUMIDOR] Error inesperado: %s", e, exc_info=True)

        # Esperar con granularidad fina para responder a stop_event rápido
        for _ in range(POLL_INTERVAL_SECONDS * 10):
            if stop_event and stop_event.is_set():
                break
            time.sleep(0.1)

    log.info("[CONSUMIDOR] Loop detenido.")


# ─────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────

def main() -> None:
    """
    Punto de entrada principal del Nexus Event Bus.
    1. Inicializa la BD.
    2. Crea un tenant de demostración.
    3. Publica un lead de demostración.
    4. Arranca el consumidor en hilo de fondo.
    5. Permite interrumpir con Ctrl+C.
    """
    log.info("══════════════════════════════════════════")
    log.info("   NEXUS EVENT BUS — Protocolo 1000%%     ")
    log.info("══════════════════════════════════════════")

    init_database()

    # Crear tenant de demo si no existe
    demo_tenant = get_tenant_by_api_key("demo-key-12345")
    if not demo_tenant:
        demo = create_tenant("Demo Client", "demo@nexus.local", "Soy tu vendedor de demostración")
        demo_tenant_id = demo.get("tenant_id")
        log.info("[MAIN] Tenant de demo creado: %s", demo_tenant_id)
    else:
        demo_tenant_id = demo_tenant["id"]

    # Publicar un lead de demostración al arrancar
    simulate_incoming_lead(demo_tenant_id)

    # Arrancar el consumidor en un hilo daemon
    stop_event = threading.Event()
    consumer_thread = threading.Thread(
        target=consume_queue,
        args=(stop_event,),
        name="NexusConsumer",
        daemon=True,
    )
    consumer_thread.start()

    try:
        log.info("[MAIN] Bus activo. Presiona Ctrl+C para detener.")
        while consumer_thread.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("[MAIN] Señal de interrupción recibida. Cerrando...")
        stop_event.set()
        consumer_thread.join(timeout=10)
        log.info("[MAIN] Bus detenido limpiamente.")


if __name__ == "__main__":
    main()
