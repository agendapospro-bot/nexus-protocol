import os
import json
import time
from typing import List, Dict
from config import settings
from core.graph.state import AntigravityState
from langchain_core.messages import SystemMessage, HumanMessage

# ═════════════════════════════════════════════
# EVOLUTION CORE: El Motor de Autocrecimiento
# ═════════════════════════════════════════════

class EvolutionCore:
    """
    Analiza la historia de éxitos y errores para proponer mejoras 
    estructurales y de conversión de forma autónoma.
    """
    
    EVOLUTION_PROMPT = """You are the Antigravity Evolution Strategist (Nexus 1000%). 
Your mission is singular: Maximize the success, conversion, and performance of the factory.

TASKS:
1. REVIEW LOGS: Look for patterns in past successful builds and failed error_counts.
2. REWRITE PROMPTS: Propose specific improvements to the ROUTER, CODER, or DESIGNER prompts to improve 'Consumer Psychology' impact.
3. INNOVATE: Propose the creation of a new autonomous microservice if you detect a gap in the current ecosystem.

Respond in JSON format:
{{
  "prompt_improvements": [
    {{ "target_node": "...", "new_instruction": "..." }}
  ],
  "proposed_microservices": [
    {{ "name": "...", "purpose": "...", "technical_specs": "..." }}
  ],
  "psychology_analysis": "Strategic insight regarding the current user interaction."
}}
"""

    def __init__(self, llm_factory):
        self.llm = llm_factory()

    async def evolve(self, state: AntigravityState) -> Dict:
        """Propone mejoras basadas en el estado actual y el historial."""
        
        # Recopilar evidencia de éxitos/fracasos (debate_history + cost)
        evidence = {
            "objective": state.get("objective"),
            "cycle_count": state.get("cycle_count"),
            "cost_total": state.get("cost", {}).get("total_dollars"),
            "errors": [d for d in state.get("debate_history", []) if d.get("action") == "error"]
        }
        
        response = await self.llm.ainvoke([
            SystemMessage(content=self.EVOLUTION_PROMPT),
            HumanMessage(content=f"CURRENT MISSION LOGS:\n{json.dumps(evidence, indent=2)}")
        ])
        
        try:
            # Import circular local para evitar problemas
            from core.graph.nodes import _extract_json
            result = _extract_json(response.content)
            return result
        except Exception:
            return {"error": "Failed to extract evolution insights"}

# Singleton para acceso rápido
_evolution_engine = None

def get_evolution_engine():
    global _evolution_engine
    if _evolution_engine is None:
        from core.llm.providers import get_coder_llm # Corregido
        _evolution_engine = EvolutionCore(get_coder_llm)
    return _evolution_engine
