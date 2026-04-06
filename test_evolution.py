import asyncio
import json
from core.evolution.evolution_core import get_evolution_engine

async def test_evolution():
    print("--- 🧬 Iniciando Protocolo Nexus 1000% ---")
    engine = get_evolution_engine()
    
    # Simular un estado de alto rendimiento
    mock_state = {
        "objective": "E-commerce de Ropa Deportiva Profesional (Velocity Active)",
        "cycle_count": 12,
        "cost": {"total_dollars": 0.45},
        "debate_history": [
            {"round": 1, "agent_role": "coder", "action": "code", "summary": "UI Base terminada"},
            {"round": 5, "agent_role": "qa", "action": "error", "summary": "Error en el grid de productos (CORS)"}
        ]
    }
    
    insight = await engine.evolve(mock_state)
    print("\n--- 🧠 PRIMERA PROPUESTA AUTÓNOMA DEL NEXUS ---")
    print(json.dumps(insight, indent=2))

if __name__ == "__main__":
    asyncio.run(test_evolution())
