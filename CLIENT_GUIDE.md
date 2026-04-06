# 📱 Guía de Cliente — Sistema Nexus

Bienvenido a **Nexus Protocol** — tu sistema automatizado de leads y ventas por voz.

---

## PASO 1 — Registrarse

1. Ve a: `https://tuapp.up.railway.app/tenant/register`
2. Ingresa:
   - **Nombre de tu negocio** (ej: "Clínica Dental Sonrisa")
   - **Email** (para recuperar tu cuenta)
3. Copia tu **API Key** (guárdala en un lugar seguro)

---

## PASO 2 — Acceder al Dashboard

1. Ve a: `https://tuapp.up.railway.app/client/login`
2. Pega tu **API Key**
3. Accede a tu dashboard personalizado

---

## PASO 3 — Configurar tu Vendedor de Voz

En tu dashboard, encontrarás la sección **"Configura tu vendedor de voz"**.

Aquí puedes escribir exactamente qué debe decir el agente cuando llama a un cliente:

```
Ejemplo:
"Hola, soy tu asesor dental de la Clínica Sonrisa. 
Vimos que te interesa una consulta gratis. 
¿Te parece bien mañana a las 10 de la mañana?"
```

El sistema usará este texto para todas las llamadas.

---

## PASO 4 — Obtener Leads

Hay 3 formas de enviar leads al sistema:

### Opción A — Formulario en tu web
```
<form action="https://tuapp.up.railway.app/leads/new" method="POST">
  <input type="text" name="name" placeholder="Tu nombre"/>
  <input type="tel" name="phone" placeholder="Tu teléfono"/>
  <input type="text" name="intent" placeholder="¿Qué necesitas?"/>
  <input type="hidden" name="api_key" value="TU_API_KEY"/>
  <button>Solicitar consulta</button>
</form>
```

### Opción B — API directa
```bash
curl -X POST https://tuapp.up.railway.app/leads/new \
  -F "name=Juan Pérez" \
  -F "phone=+57 300 123 4567" \
  -F "intent=Quiero limpieza dental" \
  -F "api_key=TU_API_KEY"
```

### Opción C — Desde TikTok/Instagram (automático)
Próximamente: integración con pixel de TikTok y Meta para capturar leads automáticamente.

---

## PASO 5 — Monitorear Leads

En tu dashboard verás:
- **Leads totales** — cuántos leads has recibido
- **Pendientes** — leads que aún no hemos llamado
- **Cerrados** — leads que ya fueron llamados

---

## Preguntas Frecuentes

**¿Qué sucede cuando un lead llega?**
- Sistema detecta el lead en 5 segundos
- Marca como "processing"
- Llamamos al cliente automáticamente con tu script de voz
- Marca como "closed" cuando termina

**¿Puedo cambiar lo que dice el vendedor?**
Sí. Ve a tu dashboard, actualiza el "Prompt de voz" y haz clic en guardar.

**¿Funciona 24/7?**
Sí, el sistema está en la nube y corre todo el tiempo.

**¿Qué pasa si el cliente no contesta?**
Intentamos de nuevo en 30 minutos. Máximo 3 intentos.

**¿Cómo integro mi formulario?**
Copia el formulario de la Opción A arriba y reemplaza `TU_API_KEY` con la tuya.

---

## Soporte

¿Problemas? Contacta a: support@nexus-protocol.com

---

**Tu sistema está listo. ¡Bienvenido al futuro de las ventas automatizadas!** 🚀
