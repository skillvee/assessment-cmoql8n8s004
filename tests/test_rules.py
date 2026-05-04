"""Tests unitarios de las reglas determinísticas (Capa 1) y parsing defensivo."""
import pandas as pd
import pytest

from app.agents.rules import (
    NUMERIC_COLUMNS,
    coerce_numeric_columns,
    descuento_menor_a_precio_bruto,
    monto_descuento_no_negativo,
    precio_bruto_positivo,
    venta_neta_no_negativa,
)


# ---------------------------------------------------------------------------
# venta_neta_no_negativa
# ---------------------------------------------------------------------------

def test_venta_neta_pasa_con_montos_positivos():
    df = pd.DataFrame({"venta_neta": [100.0, 200.0, 0.0]})
    assert venta_neta_no_negativa(df) is None


def test_venta_neta_falla_con_monto_negativo():
    df = pd.DataFrame({"venta_neta": [100.0, -50.0, 200.0]})
    v = venta_neta_no_negativa(df)
    assert v is not None
    assert v.severity == "hard"
    assert v.rows_affected == 1


def test_venta_neta_skip_si_columna_ausente():
    """Si la query no trajo la columna, la regla no aplica."""
    df = pd.DataFrame({"otra_columna": [1, 2, 3]})
    assert venta_neta_no_negativa(df) is None


# ---------------------------------------------------------------------------
# descuento_menor_a_precio_bruto
# ---------------------------------------------------------------------------

def test_descuento_pasa_cuando_es_menor():
    df = pd.DataFrame({
        "precio_bruto": [100.0, 200.0],
        "monto_descuento": [10.0, 20.0],
    })
    assert descuento_menor_a_precio_bruto(df) is None


def test_descuento_falla_cuando_excede_precio_bruto():
    df = pd.DataFrame({
        "precio_bruto": [100.0, 200.0],
        "monto_descuento": [150.0, 20.0],
    })
    v = descuento_menor_a_precio_bruto(df)
    assert v is not None
    assert v.rows_affected == 1


def test_descuento_skip_si_falta_alguna_columna():
    df = pd.DataFrame({"precio_bruto": [100.0]})  # falta monto_descuento
    assert descuento_menor_a_precio_bruto(df) is None


# ---------------------------------------------------------------------------
# monto_descuento_no_negativo
# ---------------------------------------------------------------------------

def test_descuento_no_negativo_pasa():
    df = pd.DataFrame({"monto_descuento": [0.0, 10.0, 50.0]})
    assert monto_descuento_no_negativo(df) is None


def test_descuento_no_negativo_falla():
    df = pd.DataFrame({"monto_descuento": [-5.0, 10.0]})
    v = monto_descuento_no_negativo(df)
    assert v is not None
    assert v.rows_affected == 1


# ---------------------------------------------------------------------------
# precio_bruto_positivo
# ---------------------------------------------------------------------------

def test_precio_bruto_positivo_pasa():
    df = pd.DataFrame({"precio_bruto": [10.0, 100.0, 1.0]})
    assert precio_bruto_positivo(df) is None


def test_precio_bruto_falla_con_cero_o_negativo():
    df = pd.DataFrame({"precio_bruto": [10.0, 0.0, -5.0]})
    v = precio_bruto_positivo(df)
    assert v is not None
    assert v.rows_affected == 2


# ---------------------------------------------------------------------------
# coerce_numeric_columns — parsing defensivo
# ---------------------------------------------------------------------------

def test_coerce_convierte_strings_a_numerico():
    """Caso reportado por Valentina: montos llegando como strings desde
    el warehouse legacy."""
    df = pd.DataFrame({
        "venta_neta": ["100.5", "200", "300.75"],
        "precio_bruto": ["10", "20", "30"],
        "monto_descuento": ["1", "2", "3"],
    })
    coerced, violation = coerce_numeric_columns(df)
    assert violation is None
    for col in NUMERIC_COLUMNS:
        assert pd.api.types.is_numeric_dtype(coerced[col])


def test_coerce_no_toca_columnas_ya_numericas():
    df = pd.DataFrame({"venta_neta": [1.0, 2.0, 3.0]})
    coerced, violation = coerce_numeric_columns(df)
    assert violation is None
    pd.testing.assert_series_equal(coerced["venta_neta"], df["venta_neta"])


def test_coerce_emite_violation_si_demasiados_nan():
    """Si lo que decía ser monetario es texto en su mayoría, no validamos
    sobre ruido — emitimos Violation."""
    df = pd.DataFrame({
        "venta_neta": ["foo", "bar", "baz", "100"],  # 75% no parseable
    })
    _, violation = coerce_numeric_columns(df)
    assert violation is not None
    assert violation.rule_name == "data_no_interpretable"


def test_coerce_ignora_columnas_ausentes():
    df = pd.DataFrame({"otra": [1, 2, 3]})
    coerced, violation = coerce_numeric_columns(df)
    assert violation is None
    assert "otra" in coerced.columns