"""
Validator Agent (Capas 1 / 2 / 3) registrado en el dispatcher global.

Mantiene el contrato que el test existente verifica:
    {"valid": bool, "errors": list, "partial": bool}

`partial=True` indica que la Capa 3 (LLM) falló por timeout o red y se
permitió el resultado en lugar de bloquear (política diferenciada — ver
docs/validator_agent_spec_v1.md §6).
"""
from __future__ import annotations

import asyncio
from typing import Any

import pandas as pd

from app.agents.rules import (
    Violation,
    coerce_numeric_columns,
    get_registered_rules,
)
from app.utils.dispatcher import dispatcher
from app.utils.logger import logger

# Timeout duro para la llamada al LLM en Capa 3. Definido aquí (no en el
# servicio LLM global) porque es específico del validator: otros call sites
# de Claude pueden tolerar más latencia.
LLM_TIMEOUT_SECONDS = 0.8


def _ok() -> dict[str, Any]:
    return {"valid": True, "errors": [], "partial": False}


def _fail(violation: Violation) -> dict[str, Any]:
    return {"valid": False, "errors": [violation], "partial": False}


def _ok_partial() -> dict[str, Any]:
    """Capa 3 falló por timeout/red — permitimos el resultado pero lo
    marcamos como sospechoso para downstream / observabilidad."""
    return {"valid": True, "errors": [], "partial": True}


# ---------------------------------------------------------------------------
# Capas
# ---------------------------------------------------------------------------

def _layer1_deterministic(df: pd.DataFrame) -> Violation | None:
    """Itera el registry de reglas y devuelve la primera Violation o None."""
    for name, rule_fn in get_registered_rules():
        try:
            violation = rule_fn(df)
        except Exception as e:
            # Una regla mal escrita no debe tumbar todo el pipeline.
            logger.exception(f"Rule '{name}' raised unexpectedly: {e}")
            continue
        if violation is not None:
            return violation
    return None


def _layer2_statistical(df: pd.DataFrame) -> Violation | None:
    """Capa 2 — reglas estadísticas (outliers, rangos vs baseline histórico).

    Stub para v1: la pregunta abierta del spec sobre el origen de los
    baselines (offline vs on-the-fly) sigue abierta. Cuando se resuelva
    con Valentina, esta función se llena.

    Devuelve None mientras no esté implementada para no bloquear el pipeline.
    """
    return None


async def _layer3_semantic(df: pd.DataFrame) -> tuple[Violation | None, bool]:
    """Capa 3 — validación semántica con LLM.

    Devuelve `(violation_or_none, partial_flag)`:
    - `(None, False)` → todo OK según el LLM
    - `(Violation, False)` → el LLM encontró inconsistencia
    - `(None, True)` → timeout / error de red, fallback abierto

    Stub seguro para v1: la integración del prompt y del client LLM se
    completa una vez arreglado `app/services/llm.py` (ver spec §7).
    Por ahora devuelve OK sin invocar la API para no romper en CI ni en
    desarrollo sin ANTHROPIC_API_KEY.
    """
    try:
        # Cuando esté implementado:
        #   summary = _summarize_dataframe(df)
        #   violation = await asyncio.wait_for(
        #       _call_llm_validator(summary),
        #       timeout=LLM_TIMEOUT_SECONDS,
        #   )
        #   return (violation, False)
        return (None, False)
    except asyncio.TimeoutError:
        logger.warning(
            "validator.layer3.timeout",
            extra={"timeout_s": LLM_TIMEOUT_SECONDS},
        )
        return (None, True)
    except Exception as e:
        # Errores transitorios de red / API: política Opción C — permitir
        # con flag partial. Bloquear el dashboard cada vez que Anthropic
        # esté lenta acoplaría disponibilidad del producto a la del proveedor.
        logger.warning(f"validator.layer3.error: {e}")
        return (None, True)


# ---------------------------------------------------------------------------
# Entry point registrado en el dispatcher
# ---------------------------------------------------------------------------

@dispatcher.register_validator(name="business_rules_validator")
async def validate_business_rules(df: pd.DataFrame) -> dict[str, Any]:
    """Valida un DataFrame contra reglas de negocio en cascada.

    Short-circuit: la primera capa que detecte una violación corta la
    ejecución y bloquea. La mayoría de queries pasan limpio en Capa 1
    y nunca llegan a Capa 3 (LLM) — esto es lo que mantiene el p95
    bajo el target de 2s.
    """
    if df is None or df.empty:
        # DataFrame vacío es válido (la query simplemente no devolvió filas).
        # Tests existentes asumen este comportamiento.
        return _ok()

    # Parsing defensivo: la data legacy a veces trae montos como strings
    # por el casteo en PostgreSQL.
    df_coerced, coercion_violation = coerce_numeric_columns(df)
    if coercion_violation is not None:
        return _fail(coercion_violation)

    # Capa 1
    v1 = _layer1_deterministic(df_coerced)
    if v1 is not None:
        return _fail(v1)

    # Capa 2
    v2 = _layer2_statistical(df_coerced)
    if v2 is not None:
        return _fail(v2)

    # Capa 3
    v3, partial = await _layer3_semantic(df_coerced)
    if v3 is not None:
        return _fail(v3)
    if partial:
        return _ok_partial()

    return _ok()