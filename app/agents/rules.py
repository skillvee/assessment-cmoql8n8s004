"""
Registry interno de reglas de negocio determinísticas (Capa 1 del Validator).

Las reglas se registran con `@register_rule` y se ejecutan vectorizadas sobre
un DataFrame ya coercido (ver `coerce_numeric_columns`). Cada regla devuelve
un `Violation` si encuentra problema o `None` si la data es válida.

Diseño:
- Registry local del módulo (NO el Dispatcher global) para mantener
  granularidad por regla sin contaminar la utilidad compartida.
- Reglas tolerantes a columnas ausentes: si una regla aplica a una columna
  que no está en el DataFrame, devuelve None (no es responsabilidad de la
  regla saber qué query se ejecutó).
- Vectorizado: nunca iteramos filas. Budget Capa 1 < 50ms.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Tipos
# ---------------------------------------------------------------------------

Severity = Literal["hard", "soft"]
Layer = Literal["deterministic", "statistical", "semantic"]


@dataclass
class Violation:
    """Resultado de una regla violada. `user_message` es el texto que se
    muestra en Chainlit — no debe contener nombres de columna crudos ni
    detalles internos."""
    rule_name: str
    layer: Layer
    severity: Severity
    user_message: str
    rows_affected: Optional[int] = None


RuleFn = Callable[[pd.DataFrame], Optional[Violation]]


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_RULES: list[tuple[str, RuleFn]] = []


def register_rule(name: str) -> Callable[[RuleFn], RuleFn]:
    """Decorador para registrar una regla determinística.

    El orden de registro es el orden de ejecución. Como hay short-circuit
    en el validator (la primera Violation aborta), conviene poner las
    reglas más baratas y de mayor impacto primero.
    """
    def decorator(fn: RuleFn) -> RuleFn:
        _RULES.append((name, fn))
        return fn
    return decorator


def get_registered_rules() -> list[tuple[str, RuleFn]]:
    """Expuesto para testing y para que el validator itere las reglas."""
    return list(_RULES)


# ---------------------------------------------------------------------------
# Parsing defensivo
# ---------------------------------------------------------------------------

NUMERIC_COLUMNS = ("venta_neta", "precio_bruto", "monto_descuento")
"""Columnas monetarias prioritarias según alineación con Valentina (issue #402).

Vienen del warehouse legacy a veces como strings por temas de casteo en
PostgreSQL — hay que coercer ANTES de aplicar reglas."""

# Si una coerción genera más de este % de NaN, asumimos que la columna no
# es lo que decía ser y emitimos una Violation en lugar de seguir validando
# ruido. Threshold conservador para v1.
COERCION_NAN_THRESHOLD = 0.5


def coerce_numeric_columns(
    df: pd.DataFrame,
    columns: tuple[str, ...] = NUMERIC_COLUMNS,
) -> tuple[pd.DataFrame, Optional[Violation]]:
    """Coerce columnas monetarias a numérico de forma idempotente.

    - Si la columna ya es numérica, no hace nada.
    - Si es string (caso legacy), aplica `pd.to_numeric(errors='coerce')`.
    - Si la coerción produce demasiados NaN, devuelve una Violation
      indicando que la data es ininterpretable.

    Devuelve `(df_coerced, violation_or_none)`. Si hay violation, el caller
    debería detener el pipeline — no tiene sentido validar reglas sobre
    una columna que no es numérica.
    """
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            continue

        original_non_null = out[col].notna().sum()
        coerced = pd.to_numeric(out[col], errors="coerce")
        new_nan_count = coerced.isna().sum() - (len(out) - original_non_null)

        if original_non_null > 0:
            nan_ratio = new_nan_count / original_non_null
            if nan_ratio > COERCION_NAN_THRESHOLD:
                return out, Violation(
                    rule_name="data_no_interpretable",
                    layer="deterministic",
                    severity="hard",
                    user_message=(
                        "Los datos del reporte tienen un formato inesperado "
                        "y no se pueden validar con confianza. "
                        "Reintenta o contacta al equipo de datos."
                    ),
                )
        out[col] = coerced
    return out, None


# ---------------------------------------------------------------------------
# Reglas de negocio (Capa 1)
# ---------------------------------------------------------------------------

@register_rule("venta_neta_no_negativa")
def venta_neta_no_negativa(df: pd.DataFrame) -> Optional[Violation]:
    """La venta neta nunca debe ser negativa.

    Síntoma reportado en el issue #402: 'montos negativos' en dashboards.
    """
    col = "venta_neta"
    if col not in df.columns:
        return None
    invalid_mask = df[col] < 0
    invalid_count = int(invalid_mask.sum())
    if invalid_count > 0:
        return Violation(
            rule_name="venta_neta_no_negativa",
            layer="deterministic",
            severity="hard",
            user_message=(
                "El reporte contiene montos de venta neta negativos, "
                "lo cual no es válido. Revisa la pregunta o contacta al "
                "equipo de datos."
            ),
            rows_affected=invalid_count,
        )
    return None


@register_rule("descuento_menor_a_precio_bruto")
def descuento_menor_a_precio_bruto(df: pd.DataFrame) -> Optional[Violation]:
    """El monto de descuento no puede ser mayor al precio bruto.

    Síntoma reportado: 'descuentos absurdos'. Sólo aplica cuando ambas
    columnas están presentes — si la query no las trajo, no es nuestra
    responsabilidad inferirlo.
    """
    if "monto_descuento" not in df.columns or "precio_bruto" not in df.columns:
        return None
    invalid_mask = df["monto_descuento"] > df["precio_bruto"]
    invalid_count = int(invalid_mask.sum())
    if invalid_count > 0:
        return Violation(
            rule_name="descuento_menor_a_precio_bruto",
            layer="deterministic",
            severity="hard",
            user_message=(
                "El reporte contiene descuentos mayores al precio bruto, "
                "lo cual no es válido."
            ),
            rows_affected=invalid_count,
        )
    return None


@register_rule("monto_descuento_no_negativo")
def monto_descuento_no_negativo(df: pd.DataFrame) -> Optional[Violation]:
    """El monto de descuento debe ser >= 0. Un descuento negativo equivaldría
    a un recargo y debería viajar por una columna distinta."""
    col = "monto_descuento"
    if col not in df.columns:
        return None
    invalid_mask = df[col] < 0
    invalid_count = int(invalid_mask.sum())
    if invalid_count > 0:
        return Violation(
            rule_name="monto_descuento_no_negativo",
            layer="deterministic",
            severity="hard",
            user_message=(
                "El reporte contiene montos de descuento negativos, "
                "lo cual no es válido."
            ),
            rows_affected=invalid_count,
        )
    return None


@register_rule("precio_bruto_positivo")
def precio_bruto_positivo(df: pd.DataFrame) -> Optional[Violation]:
    """El precio bruto debe ser estrictamente positivo. Cero o negativo
    suele indicar filas placeholder o errores de carga."""
    col = "precio_bruto"
    if col not in df.columns:
        return None
    invalid_mask = df[col] <= 0
    invalid_count = int(invalid_mask.sum())
    if invalid_count > 0:
        return Violation(
            rule_name="precio_bruto_positivo",
            layer="deterministic",
            severity="hard",
            user_message=(
                "El reporte contiene precios brutos en cero o negativos, "
                "lo cual no es válido."
            ),
            rows_affected=invalid_count,
        )
    return None