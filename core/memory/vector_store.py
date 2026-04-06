"""
antigravity/core/memory/vector_store.py
Memoria a largo plazo usando FAISS (Local Index) en lugar de ChromaDB,
para evitar problemas de compilación en entornos limitados (como Windows).

Proporciona RAG sobre:
  - Código generado
  - Especificaciones aprobadas
  - Logs de debate (lecciones aprendidas)
  - Errores conocidos y sus soluciones
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import structlog
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import settings

logger = structlog.get_logger(__name__)


# ─────────────────────────────────────────────
# Colecciones predefinidas (FAISS las maneja como índices separados)
# ─────────────────────────────────────────────

COLLECTION_CODE = "code_files"
COLLECTION_SPECS = "specifications"
COLLECTION_DEBATES = "debate_logs"
COLLECTION_ERRORS = "known_errors"


class VectorMemory:
    """
    Capa de abstracción sobre FAISS para manejo de índices locales persistentes.

    Uso:
        memory = VectorMemory()
        memory.store("code_files", doc_id="main_kt", text="fun main() {}", metadata={...})
        results = memory.search("code_files", query="main activity", top_k=3)
    """

    def __init__(self) -> None:
        settings.ensure_directories()
        self.persist_dir = settings.faiss_persist_dir
        
        # Inicializa embeddings locales sin requerir GPU o compilación pesada
        # all-MiniLM-L6-v2 es lo suficientemente bueno y rápido.
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.indices: dict[str, FAISS] = {}
        self._ensure_collections()
        
    def _get_index_path(self, collection_name: str) -> Path:
        return self.persist_dir / collection_name

    def _ensure_collections(self) -> None:
        """Carga los índices desde el disco o crea unos nuevos vacíos si no existen."""
        for name in [
            COLLECTION_CODE,
            COLLECTION_SPECS,
            COLLECTION_DEBATES,
            COLLECTION_ERRORS,
        ]:
            index_path = self._get_index_path(name)
            if index_path.exists():
                try:
                    self.indices[name] = FAISS.load_local(
                        folder_path=str(index_path),
                        embeddings=self.embeddings,
                        allow_dangerous_deserialization=True # Necesario para FAISS local en langchain>=0.1
                    )
                except Exception as e:
                    logger.warning("faiss.load_failed", collection=name, error=str(e))
                    self._create_empty_index(name)
            else:
                self._create_empty_index(name)
        
        logger.info("faiss.collections_ready")

    def _create_empty_index(self, name: str) -> None:
        # FAISS requiere al menos un documento para inicializar el vectorstore en Langchain
        # así que agregamos un documento dummy y guardamos el index base.
        doc = Document(page_content="__init__", metadata={"id": "dummy"})
        self.indices[name] = FAISS.from_documents([doc], self.embeddings)
        self._save_index(name)

    def _save_index(self, collection_name: str) -> None:
        """Guarda el vector store en el disco."""
        if collection_name in self.indices:
            self.indices[collection_name].save_local(
                folder_path=str(self._get_index_path(collection_name))
            )

    def store(
        self,
        collection_name: str,
        doc_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Almacena un documento en la colección."""
        meta = metadata or {}
        meta["doc_id"] = doc_id  # Para FAISS necesitamos inyectar nuestra id
        doc = Document(page_content=text, metadata=meta)
        
        self.indices[collection_name].add_documents([doc])
        self._save_index(collection_name)
        
        logger.debug(
            "faiss.stored",
            collection=collection_name,
            doc_id=doc_id,
            text_len=len(text),
        )

    def search(
        self,
        collection_name: str,
        query: str,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Busca documentos similares usando similitud de coseno/L2 internamente.
        Si la colección tiene solo el dummy de inicio, no retornará mucho.
        `where` sirve como filtro rudimentario si se especifica clave-valor, 
        Langchain-FAISS filtra comparando metadatos.
        """
        vectorstore = self.indices.get(collection_name)
        if not vectorstore:
            return []

        # FAISS en langchain usa k en lugar de top_k
        # Soporta filter={...} para comparar metadatos
        filter_dict = where if where else None
        
        try:
            results = vectorstore.similarity_search_with_score(query, k=top_k, filter=filter_dict)
            documents = []
            for doc, distance in results:
                if doc.metadata.get("id") == "dummy":
                    continue # ignoramos nuestro documento fake
                documents.append({
                    "id": doc.metadata.get("doc_id", "unknown"),
                    "text": doc.page_content,
                    "metadata": doc.metadata,
                    "distance": float(distance),
                })
                
            logger.debug(
                "faiss.search",
                collection=collection_name,
                query_preview=query[:80],
                results=len(documents),
            )
            return documents
        except Exception as e:
            logger.error("faiss.search_failed", error=str(e), collection=collection_name)
            return []

    def store_code_file(self, path: str, content: str, task_id: str) -> None:
        """Atajo para almacenar un archivo de código."""
        self.store(
            COLLECTION_CODE,
            doc_id=f"{task_id}:{path}",
            text=content,
            metadata={"path": path, "task_id": task_id, "type": "code"},
        )

    def store_error(
        self, error_msg: str, solution: str, task_id: str, phase: str
    ) -> None:
        """Almacena un error conocido y su solución para RAG futuro."""
        import hashlib

        error_hash = hashlib.sha256(error_msg.encode()).hexdigest()[:12]
        self.store(
            COLLECTION_ERRORS,
            doc_id=f"err_{error_hash}",
            text=f"ERROR: {error_msg}\nSOLUTION: {solution}",
            metadata={
                "task_id": task_id,
                "phase": phase,
                "error_hash": error_hash,
            },
        )

    def find_similar_errors(self, error_msg: str, top_k: int = 3) -> list[dict]:
        """Busca errores similares previamente resueltos."""
        return self.search(COLLECTION_ERRORS, query=error_msg, top_k=top_k)
