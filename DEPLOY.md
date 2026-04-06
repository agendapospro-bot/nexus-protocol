# 🚀 Guía de Despliegue a Railway

Tu sistema está listo para desplegarse en la nube. Sigue estos pasos.

---

## Paso 1 — Crear cuenta en Railway

1. Ve a https://railway.app
2. Regístrate con GitHub o Google
3. Crea un nuevo proyecto

---

## Paso 2 — Conectar tu repositorio

1. Haz `git init` en esta carpeta:
```bash
git init
git add .
git commit -m "Nexus Protocol v1.0"
```

2. Sube a GitHub (o crea un repo nuevo):
```bash
git remote add origin https://github.com/TUUSUARIO/nexus-protocol.git
git push -u origin main
```

---

## Paso 3 — Configurar variables de entorno en Railway

En el dashboard de Railway, agrega estas variables:

```
OPENROUTER_API_KEY=sk-or-v1-...
TWILIO_ACCOUNT_SID=AC...
TWILIO_AUTH_TOKEN=...
TWILIO_PHONE_FROM=+18001234567
DEBUG=false
HOST=0.0.0.0
PORT=8000
```

---

## Paso 4 — Desplegar

Railway detectará automáticamente que es Python (por `requirements.txt`).

Haz clic en **"Deploy"** y espera 2-3 minutos.

Tu app estará en: `https://tuapp.up.railway.app`

---

## Paso 5 — Probar

Abre en tu navegador:
```
https://tuapp.up.railway.app/
```

Deberías ver el dashboard funcionando.

Para el formulario de leads:
```
https://tuapp.up.railway.app/form
```

---

## Variables Críticas

**TWILIO_ACCOUNT_SID** — Lo obtienes de https://www.twilio.com/console
**TWILIO_AUTH_TOKEN** — También de Twilio Console
**TWILIO_PHONE_FROM** — Un número Twilio comprado (cuesta ~$1 USD)

---

## Endpoints Disponibles

- `GET /` — Dashboard principal
- `GET /form` — Formulario de leads
- `GET /leads` — API de leads
- `GET /sales` — API de ventas
- `POST /leads/new` — Crear lead desde formulario
- `POST /process` — Iniciar pipeline Antigravity

---

¡Listo! Tu sistema está en producción.
