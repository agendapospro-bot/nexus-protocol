# 🏗️ Arquitectura del Protocolo Nexus 1000%

## Visión General

Sistema automatizado de captura, procesamiento y cierre de ventas por voz. Optimizado para ejecutarse en la nube con soporte multitenant.

```
PyVideoFactory  →  Genera contenido
(Contenido)        (Videos, posts)
        ↓
    TikTok/Instagram/YouTube
    (Distribución)
        ↓
    Cliente ve el video
    y hace click en "Consulta gratis"
        ↓
    Formulario → Nexus Bus
    (Captura de lead)
        ↓
    Lead entra a la cola (SQLite)
        ↓
    Nexus Closer
    (Agente de voz)
        ↓
    Llama al cliente automáticamente
    (Twilio)
        ↓
    Venta cerrada o seguimiento
    (Almacenado en BD)
```

---

## Componentes Principales

### 1. **Nexus Event Bus** (`nexus_event_bus.py`)
Cola de mensajes basada en SQLite que captura leads y los distribuye.

**Funciones:**
- `init_database()` — crea tablas de tenants y leads
- `create_tenant()` — registra nuevo cliente
- `simulate_incoming_lead()` — publica un lead en la cola
- `consume_queue()` — loop que procesa leads cada 5 segundos

**Tablas:**
```sql
tenants (
  id, name, email, api_key, voice_prompt, created_at
)

leads_queue (
  id, tenant_id, source, customer_intent, status, timestamp
)
```

---

### 2. **Nexus Closer** (`nexus_closer.py`)
Agente de voz que llama a clientes y cierra ventas.

**Capacidades:**
- STT (speech-to-text) — escucha lo que dice el cliente
- LLM (Llama-3 via OpenRouter) — genera respuestas inteligentes
- TTS (text-to-speech) — habla como un vendedor profesional
- Twilio — llamadas telefónicas reales
- BD persistencia — guarda ventas confirmadas en `velocity_sales.db`

**Flujo:**
```
Lead detectado
  ↓
Nexus Closer despierta
  ↓
Twilio hace llamada real
  ↓
Agente responde según voice_prompt del cliente
  ↓
Escucha respuesta del cliente
  ↓
Si [SALE_CONFIRMED: Nombre] → guardar en BD
Si [FOLLOW_UP: Nombre] → agendar seguimiento
```

---

### 3. **Social Publisher** (`social_publisher.py`)
Publicador automatizado en redes sociales.

**Plataformas soportadas:**
- TikTok (via API)
- Instagram (via Meta Graph API)
- YouTube (via Google API)

**Modo:**
- Actualmente en modo simulado (sin credenciales)
- Lista para conectar APIs reales

---

### 4. **FastAPI Web Server** (`main.py`)
Servidor HTTP que expone todos los endpoints y dashboards.

**Endpoints públicos:**
```
GET  /                          → Dashboard admin (tu vista)
GET  /tenant/register           → Página de registro para clientes
POST /tenant/register           → API de registro
GET  /client/login              → Login de cliente
GET  /client/dashboard          → Dashboard personalizado
GET  /leads                      → API de leads (requiere API Key)
GET  /sales                      → API de ventas (requiere API Key)
POST /leads/new                  → Crear lead desde formulario
POST /publish                    → Publicar en redes (requiere API Key)
POST /client/update-voice-prompt → Actualizar prompt de voz
GET  /form                       → Formulario embebible de leads
```

---

## Modelo Multitenant

Cada cliente es **completamente aislado**.

```
Flujo de autenticación:

Cliente A accede con API Key A
  ↓
Sistema verifica en tabla tenants
  ↓
Carga SOLO leads de Cliente A
  ↓
Carga SOLO ventas de Cliente A
  ↓
Usa SOLO voice_prompt de Cliente A
```

**Datos aislados:**
- Cada cliente solo ve sus leads
- Cada cliente solo ve sus ventas
- Cada cliente tiene su propio prompt de voz
- Los datos están filtrados por `tenant_id` en todas las queries

---

## Flujo de Un Lead (Ejemplo Real)

```
Tiempo: 10:00 AM
┌──────────────────────────────────────────────────────────┐
│ Cliente A (Clínica Dental Sonrisa) ve un video de TikTok│
│ sobre "blanqueamiento en 1 hora"                         │
└──────────────────────────────────────────────────────────┘
                        ↓
              Hace clic: "Consulta Gratis"
                        ↓
┌──────────────────────────────────────────────────────────┐
│ Formulario en web de Cliente A                           │
│ ✓ Nombre: María González                                │
│ ✓ Teléfono: +57 300 123 4567                             │
│ ✓ Intención: Blanqueamiento urgente                      │
│ → Envía con API Key de Cliente A                         │
└──────────────────────────────────────────────────────────┘
                        ↓
              10:00:15 AM
         Nexus Event Bus detecta lead
         → inserta en BD con tenant_id de Cliente A
                        ↓
              10:00:20 AM
         Nexus Closer lee la cola
         → encontró 1 lead de Cliente A
                        ↓
    Twilio hace llamada real a +57 300 123 4567
                        ↓
              10:00:25 AM
    Agente habla (usando voice_prompt de Cliente A):
    
    "Hola María, vimos que te interesa el blanqueamiento.
     Podemos hacerlo mañana a las 4 de la tarde.
     ¿Te queda bien?"
                        ↓
         María responde: "Sí, perfecto"
                        ↓
         Agente dice: "¡Excelente! Te mandamos confirmación
         por WhatsApp. ¡Hasta mañana!"
                        ↓
              10:01:30 AM
    Nexus guarda: [SALE_CONFIRMED: María González]
    en velocity_sales.db
                        ↓
         Lead actualizado a status: "closed"
                        ↓
    Dashboard de Cliente A muestra:
    - María González
    - Status: Closed
    - Timestamp: 10:01:30 AM
```

---

## Stack Tecnológico

| Componente | Tecnología | Ubicación |
|---|---|---|
| Web Server | FastAPI + Uvicorn | main.py |
| Event Bus | SQLite + Python | nexus_event_bus.py |
| Agente de Voz | OpenRouter (Llama-3) + Twilio | nexus_closer.py |
| STT/TTS | SpeechRecognition + pyttsx3 | nexus_closer.py |
| Publicador Social | APIs nativas de cada plataforma | social_publisher.py |
| Base de Datos | SQLite (BD, almacenamiento) | *.db |
| Despliegue | Railway / Render | Procfile |

---

## Escalabilidad

### Hoy (Prototipo)
- 1 servidor
- 1-10 clientes
- ~100 leads/día

### Mañana (Producción)
- Múltiples servidores en Railway/AWS
- 100+ clientes
- 10,000+ leads/día

**Lo que cambia:**
- BD: SQLite → PostgreSQL
- Cache: Redis para sesiones
- Queues: Celery para procesamiento asincrónico
- Logs: ELK Stack para monitoreo

---

## Costo Mensual (Producción)

| Componente | Costo |
|---|---|
| Servidor (Railway/Render) | $10-$50 |
| Base de datos (PostgreSQL) | $15-$100 |
| Twilio (llamadas) | ~$0.02/min × 5000 leads = $100-$500 |
| APIs de redes (Meta, TikTok) | Gratuito (tier free) |
| **TOTAL** | **$125-$650/mes** |

---

## Revenue Model

### Plan Basic ($99/mes)
- 100 leads/mes
- 1 número de teléfono
- Dashboard básico
- Email: support

### Plan Pro ($299/mes)
- 1000 leads/mes
- 5 números de teléfono
- Dashboard completo + analytics
- Prioridad en soporte

### Plan Enterprise ($999/mes)
- Leads ilimitados
- Múltiples números
- API access ilimitada
- Agente de voz personalizado
- Soporte dedicado

---

## Seguridad

✓ API Keys criptográficas (32 caracteres)
✓ Datos aislados por tenant
✓ HTTPS en producción
✓ No guardamos números de teléfono en texto plano
✓ Auditoría de acceso por tenant

---

## Próximos Pasos

1. **Integración real de APIs de redes**
   - Implementar OAuth 2.0 para TikTok
   - Conectar Meta Graph API para Instagram
   - Conectar YouTube Data API

2. **Analytics avanzado**
   - Tasa de conversión por cliente
   - Gráficos de leads en tiempo real
   - Duración promedio de llamadas

3. **Machine Learning**
   - Entrenamiento de voice_prompt automático
   - Predicción de probabilidad de cierre
   - Análisis de sentimiento en llamadas

4. **Integraciones**
   - CRM (HubSpot, Salesforce)
   - Email marketing (ConvertKit, Active Campaign)
   - WhatsApp Business API

---

## Documentación Adicional

- [DEPLOY.md](DEPLOY.md) — Cómo desplegar a Railway
- [CLIENT_GUIDE.md](CLIENT_GUIDE.md) — Guía de uso para clientes
- [.env](.env) — Variables de entorno necesarias

---

**Protocolo Nexus 1000% v1.0** ✓
