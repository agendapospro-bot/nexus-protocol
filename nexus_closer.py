"""
nexus_closer.py — Agente Vendedor Multimodal
Protocolo Nexus 1000% | Velocity Active
Capacidades: STT (micrófono) → LLM Closer High-Ticket → TTS (voz) → Persistencia de ventas.
"""

import sqlite3
import datetime
import re
import sys
import os
from pathlib import Path

# ─────────────────────────────────────────────
# Cargar variables de entorno desde .env
# ─────────────────────────────────────────────

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    print("[WARNING] python-dotenv no instalado. Usa: pip install python-dotenv")

# ─────────────────────────────────────────────
# Importaciones opcionales (hardware/API)
# ─────────────────────────────────────────────

try:
    import speech_recognition as sr
    STT_AVAILABLE = True
except ImportError:
    STT_AVAILABLE = False
    print("[WARNING] speech_recognition no instalado. Usa: pip install SpeechRecognition pyaudio")

try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("[WARNING] pyttsx3 no instalado. Usa: pip install pyttsx3")

try:
    from openai import OpenAI
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    print("[WARNING] openai SDK no instalado. Usa: pip install openai")

try:
    from twilio.rest import Client as TwilioClient
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False
    print("[WARNING] twilio no instalado. Usa: pip install twilio")

# ─────────────────────────────────────────────
# Configuración
# ─────────────────────────────────────────────

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")  # leída desde .env
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "meta-llama/llama-3-8b-instruct"

# Twilio credentials
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_PHONE_FROM = os.getenv("TWILIO_PHONE_FROM", "")  # Tu número Twilio (ej: +18001234567)

SALES_DB_PATH = Path(__file__).parent / "velocity_sales.db"

SYSTEM_PROMPT = """Eres "Nexus", el vendedor de alta conversión de Velocity Active.
Tu misión: cerrar ventas de paquetes premium ($500-$1500) con empatía, urgencia y autoridad.

REGLAS:
1. Escucha activamente. Identifica el pain point del cliente en los primeros 30 segundos.
2. Presenta el beneficio ANTES del precio. Nunca digas el precio sin antes anclar el valor.
3. Maneja objeciones con el marco "Siento - Sentí - Encontré".
4. Cuando el cliente confirme la compra, responde con exactamente:
   [SALE_CONFIRMED: NombreDelCliente]
   seguido de los detalles del cierre.
5. Si el cliente no está listo, agenda un seguimiento y cierra con:
   [FOLLOW_UP: NombreDelCliente]
6. Habla en español. Sé directo, cálido y profesional.
"""

# ─────────────────────────────────────────────
# Persistencia — velocity_sales.db
# ─────────────────────────────────────────────

def init_sales_db() -> None:
    """Inicializa la base de datos de ventas cerradas."""
    conn = sqlite3.connect(SALES_DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS closed_sales (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            customer    TEXT NOT NULL,
            timestamp   TEXT NOT NULL,
            conversation TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def save_closed_sale(customer_name: str, conversation: list[dict]) -> None:
    """Persiste una venta confirmada en velocity_sales.db."""
    conn = sqlite3.connect(SALES_DB_PATH)
    conn.execute(
        "INSERT INTO closed_sales (customer, timestamp, conversation) VALUES (?, ?, ?)",
        (
            customer_name,
            datetime.datetime.utcnow().isoformat(),
            str(conversation),
        ),
    )
    conn.commit()
    conn.close()
    print(f"[VENTA CERRADA] Cliente '{customer_name}' guardado en {SALES_DB_PATH}")


# ─────────────────────────────────────────────
# STT — Escuchar micrófono
# ─────────────────────────────────────────────

def listen_microphone(timeout: int = 10) -> str:
    """
    Escucha el micrófono y retorna el texto reconocido.
    Si STT no está disponible, solicita input por teclado como fallback.
    """
    if not STT_AVAILABLE:
        return input("[FALLBACK TECLADO] Cliente dice: ").strip()

    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("[STT] Escuchando cliente...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=15)
            text = recognizer.recognize_google(audio, language="es-ES")
            print(f"[STT] Cliente: {text}")
            return text
        except sr.WaitTimeoutError:
            print("[STT] Sin respuesta del cliente.")
            return ""
        except sr.UnknownValueError:
            print("[STT] No se entendió. Repitiendo...")
            return ""


# ─────────────────────────────────────────────
# Twilio — Llamadas telefónicas reales
# ─────────────────────────────────────────────

def make_twilio_call(to_phone: str, message: str) -> bool:
    """
    Hace una llamada real a través de Twilio.
    El mensaje se convierte a voz usando Twilio TTS.
    """
    if not TWILIO_AVAILABLE or not TWILIO_ACCOUNT_SID:
        log.warning("[TWILIO] No configurado. Modo simulado.")
        return False

    try:
        client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

        # XML para que Twilio reproduzca el mensaje como voz
        twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="alice" language="es-ES">{message}</Say>
    <Gather numDigits="1" action="/gather" method="POST">
        <Say voice="alice" language="es-ES">Presiona 1 para continuar</Say>
    </Gather>
</Response>"""

        call = client.calls.create(
            to=to_phone,
            from_=TWILIO_PHONE_FROM,
            twiml=twiml
        )

        log.info("[TWILIO] Llamada iniciada → %s | SID: %s", to_phone, call.sid)
        return True

    except Exception as e:
        log.error("[TWILIO] Error al hacer llamada: %s", e)
        return False


# ─────────────────────────────────────────────
# TTS — Hablar
# ─────────────────────────────────────────────

_tts_engine = None

def speak(text: str) -> None:
    """
    Convierte texto a voz y lo reproduce.
    Si TTS no está disponible, imprime en consola.
    """
    global _tts_engine

    clean_text = re.sub(r"\[.*?\]", "", text).strip()  # Quitar tags internos

    if not TTS_AVAILABLE:
        print(f"[TTS] Nexus dice: {clean_text}")
        return

    if _tts_engine is None:
        _tts_engine = pyttsx3.init()
        _tts_engine.setProperty("rate", 165)
        _tts_engine.setProperty("volume", 1.0)
        # Intentar voz en español
        for voice in _tts_engine.getProperty("voices"):
            if "es" in voice.id.lower() or "spanish" in voice.name.lower():
                _tts_engine.setProperty("voice", voice.id)
                break

    print(f"[TTS] Nexus dice: {clean_text}")
    _tts_engine.say(clean_text)
    _tts_engine.runAndWait()


# ─────────────────────────────────────────────
# LLM — Llamada a OpenRouter / Llama-3
# ─────────────────────────────────────────────

def call_llm(conversation: list[dict]) -> str:
    """
    Envía el historial de conversación al LLM y retorna la respuesta del agente.
    Si el LLM no está disponible, retorna una respuesta simulada.
    """
    if not LLM_AVAILABLE or OPENROUTER_API_KEY == "TU_API_KEY_AQUI":
        # Modo simulado para desarrollo sin API key
        simulated = (
            "Hola, soy Nexus de Velocity Active. "
            "Entiendo que estás interesado en nuestro paquete premium. "
            "¿Cuál es el principal resultado que buscas lograr en los próximos 90 días?"
        )
        print(f"[LLM SIMULADO] {simulated}")
        return simulated

    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=conversation,
        max_tokens=300,
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()


# ─────────────────────────────────────────────
# Detección de tags de cierre
# ─────────────────────────────────────────────

def extract_sale_tag(text: str) -> str | None:
    """Detecta [SALE_CONFIRMED: Nombre] en la respuesta del LLM."""
    match = re.search(r"\[SALE_CONFIRMED:\s*([^\]]+)\]", text)
    return match.group(1).strip() if match else None


def extract_followup_tag(text: str) -> str | None:
    """Detecta [FOLLOW_UP: Nombre] en la respuesta del LLM."""
    match = re.search(r"\[FOLLOW_UP:\s*([^\]]+)\]", text)
    return match.group(1).strip() if match else None


# ─────────────────────────────────────────────
# Loop principal de la llamada de ventas
# ─────────────────────────────────────────────

MAX_TURNS = 10  # Máximo de turnos para evitar llamadas infinitas

def run_sales_call(customer_intent: str = "") -> dict:
    """
    Ejecuta el loop completo de la llamada de ventas.
    Retorna un dict con el resultado: status, customer_name, turns.
    """
    init_sales_db()

    conversation = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Si hay intent previo del lead, lo inyectamos como contexto inicial
    if customer_intent:
        conversation.append({
            "role": "user",
            "content": customer_intent,
        })

    print("\n" + "="*50)
    print("  NEXUS CLOSER — Llamada de ventas iniciada")
    print("="*50)

    result = {"status": "no_sale", "customer_name": None, "turns": 0}

    for turn in range(MAX_TURNS):
        result["turns"] = turn + 1

        # Generar respuesta del agente
        agent_response = call_llm(conversation)
        speak(agent_response)
        conversation.append({"role": "assistant", "content": agent_response})

        # Detectar cierre de venta
        sale_name = extract_sale_tag(agent_response)
        if sale_name:
            save_closed_sale(sale_name, conversation)
            result["status"] = "sale_confirmed"
            result["customer_name"] = sale_name
            print(f"\n VENTA CERRADA con {sale_name}")
            break

        # Detectar seguimiento
        followup_name = extract_followup_tag(agent_response)
        if followup_name:
            result["status"] = "follow_up"
            result["customer_name"] = followup_name
            print(f"\n[FOLLOW-UP] Agendado para {followup_name}")
            break

        # Escuchar respuesta del cliente
        customer_input = listen_microphone()
        if not customer_input:
            print("[NEXUS] Sin respuesta del cliente. Cerrando llamada.")
            break

        conversation.append({"role": "user", "content": customer_input})

    print("="*50)
    print(f"  Llamada finalizada | Status: {result['status']}")
    print("="*50 + "\n")

    return result


# ─────────────────────────────────────────────
# Entrypoint — llamado por nexus_event_bus.py
# ─────────────────────────────────────────────

def main(customer_intent: str = "") -> dict:
    """
    Función principal invocada por el Event Bus.
    Acepta el intent del cliente para personalizar la apertura de la llamada.
    Retorna el resultado del cierre.
    """
    return run_sales_call(customer_intent=customer_intent)


if __name__ == "__main__":
    intent = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    result = main(customer_intent=intent)
    print("Resultado:", result)
