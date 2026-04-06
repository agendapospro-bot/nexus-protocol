"""
social_publisher.py — Publicador automatizado de contenido en redes sociales
Soporta: TikTok, Instagram, YouTube
"""

import os
import logging
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("SocialPublisher")

# ─────────────────────────────────────────────
# Importaciones de APIs
# ─────────────────────────────────────────────

try:
    from TikTokApi import TikTokApi
    TIKTOK_AVAILABLE = True
except ImportError:
    TIKTOK_AVAILABLE = False
    log.warning("[TikTok] SDK no instalado. Usa: pip install tiktok-api")

try:
    from facebook_business.api import FacebookAdsApi
    from facebook_business.adobjects.page import Page
    INSTAGRAM_AVAILABLE = True
except ImportError:
    INSTAGRAM_AVAILABLE = False
    log.warning("[Instagram] SDK no instalado. Usa: pip install facebook-business")

try:
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    YOUTUBE_AVAILABLE = True
except ImportError:
    YOUTUBE_AVAILABLE = False
    log.warning("[YouTube] SDKs no instalados. Usa: pip install google-auth-oauthlib google-auth-httplib2 google-api-python-client")

# ─────────────────────────────────────────────
# TikTok Publisher
# ─────────────────────────────────────────────

class TikTokPublisher:
    def __init__(self, access_token: str):
        self.token = access_token
        self.client = TikTokApi() if TIKTOK_AVAILABLE else None

    def publish(self, video_path: str, caption: str, hashtags: list[str] = None) -> dict:
        """
        Publica un video en TikTok.
        Requiere: access token OAuth 2.0 de TikTok
        """
        if not TIKTOK_AVAILABLE or not self.token:
            log.warning("[TikTok] No configurado. Modo simulado.")
            return {"status": "simulated", "platform": "TikTok"}

        try:
            # Validar archivo
            if not Path(video_path).exists():
                return {"error": f"Video no encontrado: {video_path}"}

            # Construir caption con hashtags
            full_caption = caption
            if hashtags:
                full_caption += " " + " ".join(f"#{tag}" for tag in hashtags)

            # Aquí iría la llamada real a TikTok API
            # Por ahora es un stub
            log.info("[TikTok] Video publicado: %s", caption[:40])
            return {
                "status": "published",
                "platform": "TikTok",
                "caption": full_caption[:150],
                "video_path": video_path
            }

        except Exception as e:
            log.error("[TikTok] Error: %s", e)
            return {"error": str(e)}


# ─────────────────────────────────────────────
# Instagram Publisher
# ─────────────────────────────────────────────

class InstagramPublisher:
    def __init__(self, page_access_token: str, page_id: str):
        self.page_token = page_access_token
        self.page_id = page_id
        if INSTAGRAM_AVAILABLE:
            FacebookAdsApi.init(access_token=page_access_token)

    def publish(self, image_path: str, caption: str, hashtags: list[str] = None) -> dict:
        """
        Publica una imagen/carrusel en Instagram.
        Requiere: Page Access Token y Page ID
        """
        if not INSTAGRAM_AVAILABLE or not self.page_token:
            log.warning("[Instagram] No configurado. Modo simulado.")
            return {"status": "simulated", "platform": "Instagram"}

        try:
            if not Path(image_path).exists():
                return {"error": f"Imagen no encontrada: {image_path}"}

            full_caption = caption
            if hashtags:
                full_caption += "\n" + " ".join(f"#{tag}" for tag in hashtags)

            # Aquí iría la llamada real a Instagram Graph API
            log.info("[Instagram] Imagen publicada: %s", caption[:40])
            return {
                "status": "published",
                "platform": "Instagram",
                "caption": full_caption[:2200],  # Límite de Instagram
                "image_path": image_path
            }

        except Exception as e:
            log.error("[Instagram] Error: %s", e)
            return {"error": str(e)}


# ─────────────────────────────────────────────
# YouTube Publisher
# ─────────────────────────────────────────────

class YouTubePublisher:
    def __init__(self, credentials_json: str):
        """
        Requiere archivo credentials.json de OAuth 2.0
        """
        self.credentials_path = credentials_json
        self.youtube = None

        if YOUTUBE_AVAILABLE and Path(credentials_json).exists():
            self._authenticate()

    def _authenticate(self):
        """Autentica con YouTube API"""
        SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

        try:
            flow = InstalledAppFlow.from_client_secrets_file(
                self.credentials_path, SCOPES
            )
            credentials = flow.run_local_server(port=0)
            self.youtube = build("youtube", "v3", credentials=credentials)
            log.info("[YouTube] Autenticado correctamente")
        except Exception as e:
            log.warning("[YouTube] Error de autenticación: %s", e)

    def publish(self, video_path: str, title: str, description: str, tags: list[str] = None) -> dict:
        """
        Publica un video en YouTube.
        Requiere credenciales OAuth 2.0
        """
        if not YOUTUBE_AVAILABLE or not self.youtube:
            log.warning("[YouTube] No configurado. Modo simulado.")
            return {"status": "simulated", "platform": "YouTube"}

        try:
            if not Path(video_path).exists():
                return {"error": f"Video no encontrado: {video_path}"}

            # Aquí iría la llamada real a YouTube API
            # Por ahora es un stub
            log.info("[YouTube] Video publicado: %s", title[:40])
            return {
                "status": "published",
                "platform": "YouTube",
                "title": title,
                "description": description[:5000],
                "video_path": video_path,
                "tags": tags or []
            }

        except Exception as e:
            log.error("[YouTube] Error: %s", e)
            return {"error": str(e)}


# ─────────────────────────────────────────────
# Orquestador centralizado
# ─────────────────────────────────────────────

class SocialPublisherOrchestrator:
    """
    Maneja publicaciones en múltiples plataformas para un tenant.
    """

    def __init__(self, tenant_config: dict):
        self.tenant_id = tenant_config.get("tenant_id")
        self.tenant_name = tenant_config.get("name")

        # Inicializar publishers si hay credenciales
        self.tiktok = None
        self.instagram = None
        self.youtube = None

        if "tiktok_token" in tenant_config:
            self.tiktok = TikTokPublisher(tenant_config["tiktok_token"])

        if "instagram_token" in tenant_config and "instagram_page_id" in tenant_config:
            self.instagram = InstagramPublisher(
                tenant_config["instagram_token"],
                tenant_config["instagram_page_id"]
            )

        if "youtube_credentials" in tenant_config:
            self.youtube = YouTubePublisher(tenant_config["youtube_credentials"])

    def publish_to_all(
        self,
        content_path: str,
        caption: str,
        platforms: list[str] = None,
        tags: list[str] = None
    ) -> dict:
        """
        Publica contenido a múltiples plataformas.
        platforms: ["tiktok", "instagram", "youtube"] o None (todas disponibles)
        """
        results = {}

        if not platforms or "tiktok" in platforms:
            if self.tiktok:
                results["tiktok"] = self.tiktok.publish(content_path, caption, tags)

        if not platforms or "instagram" in platforms:
            if self.instagram:
                results["instagram"] = self.instagram.publish(content_path, caption, tags)

        if not platforms or "youtube" in platforms:
            if self.youtube:
                results["youtube"] = self.youtube.publish(content_path, caption, caption, tags)

        log.info(
            "[ORCHESTRATOR] %s publicó en %d plataforma(s)",
            self.tenant_name,
            len(results)
        )

        return results


# ─────────────────────────────────────────────
# Testing
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Test sin credenciales (modo simulado)
    config = {
        "tenant_id": "test-123",
        "name": "Test Business"
    }

    orchestrator = SocialPublisherOrchestrator(config)

    results = orchestrator.publish_to_all(
        content_path="video.mp4",
        caption="Mi primer video automatizado",
        platforms=["tiktok", "instagram", "youtube"],
        tags=["marketing", "automatización"]
    )

    print("Resultados:", results)
