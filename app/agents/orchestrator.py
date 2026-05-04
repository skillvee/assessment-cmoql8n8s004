from typing import Dict, Any
from app.agents.query_agent import QueryAgent
# Importar el módulo del validator garantiza que el decorador
# @dispatcher.register_validator se ejecute y el validator quede registrado.
import app.agents.validator  # noqa: F401  -- side effect: registers validator
from app.utils.logger import logger
from app.utils.dispatcher import dispatcher

# Mensaje genérico para Chainlit cuando no hay un user_message específico
# (por ejemplo, si una excepción no manejada llega al dispatcher).
GENERIC_VALIDATION_ERROR = (
    "El reporte generado contiene datos inconsistentes y no se puede mostrar. "
    "Reintenta o contacta al equipo de datos."
)


class Orchestrator:
    def __init__(self):
        self.query_agent = QueryAgent()

    async def process_request(self, user_query: str) -> Dict[str, Any]:
        logger.info(f"Processing user query: {user_query}")

        # 1. Generate and execute SQL
        query_result = await self.query_agent.execute(user_query)

        if not query_result.get("success"):
            return {"error": "Failed to generate valid results"}

        dataset = query_result.get("data")

        # 2. Validate dataset against business rules (issue #402)
        validation_results = await dispatcher.run_validators(dataset)

        for result in validation_results:
            if not result.get("passed"):
                # Extraer user_message del primer Violation con fallback
                # genérico. Las Violations vienen como objetos del dataclass;
                # también toleramos strings (cuando el dispatcher reportó
                # excepciones no manejadas como str(e)).
                errors = result.get("errors") or []
                user_message = GENERIC_VALIDATION_ERROR
                if errors:
                    first = errors[0]
                    user_message = getattr(first, "user_message", None) or GENERIC_VALIDATION_ERROR
                logger.warning(
                    f"Validation failed by '{result.get('validator')}' — "
                    f"blocking response to UI."
                )
                return {
                    "status": "error",
                    "error_code": "VALIDATION_FAILED",
                    "message": user_message,
                }

        # Nota: el campo `partial` (Capa 3 con fallback abierto) no se
        # propaga aún por el dispatcher — su shape actual es
        # {validator, passed, errors}. El validator lo loguea por su lado
        # vía logger.warning("validator.layer3.timeout"). Si más adelante
        # queremos propagarlo a la respuesta de la API, hay que extender
        # `dispatcher.run_validators` para preservar campos extra.

        return {
            "status": "success",
            "data": dataset,
            "metadata": query_result.get("metadata"),
        }