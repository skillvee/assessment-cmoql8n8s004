"""Tests del Validator Agent — contrato, short-circuit y fallback de LLM."""
from unittest.mock import patch

import pandas as pd
import pytest

from app.agents import validator as validator_module
from app.agents.rules import Violation
from app.agents.validator import validate_business_rules


# ---------------------------------------------------------------------------
# Contrato (smoke test heredado, sigue siendo el contrato del dispatcher)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_validator_returns_expected_shape(empty_dataset):
    """El dispatcher espera dict con 'valid' y 'errors'."""
    result = await validate_business_rules(empty_dataset)
    assert isinstance(result, dict)
    assert "valid" in result
    assert "errors" in result


@pytest.mark.asyncio
async def test_dataframe_vacio_es_valido(empty_dataset):
    result = await validate_business_rules(empty_dataset)
    assert result["valid"] is True
    assert result["errors"] == []
    assert result["partial"] is False


@pytest.mark.asyncio
async def test_dataframe_limpio_pasa_todas_las_capas():
    df = pd.DataFrame({
        "venta_neta": [100.0, 200.0],
        "precio_bruto": [120.0, 250.0],
        "monto_descuento": [20.0, 50.0],
    })
    result = await validate_business_rules(df)
    assert result["valid"] is True
    assert result["errors"] == []


# ---------------------------------------------------------------------------
# Capa 1 bloquea
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_venta_neta_negativa_bloquea():
    df = pd.DataFrame({"venta_neta": [100.0, -50.0]})
    result = await validate_business_rules(df)
    assert result["valid"] is False
    assert len(result["errors"]) == 1
    v = result["errors"][0]
    assert isinstance(v, Violation)
    assert v.rule_name == "venta_neta_no_negativa"
    assert v.user_message  # presente y no vacío


@pytest.mark.asyncio
async def test_descuento_excede_precio_bruto_bloquea():
    df = pd.DataFrame({
        "venta_neta": [100.0],
        "precio_bruto": [100.0],
        "monto_descuento": [150.0],  # > precio_bruto
    })
    result = await validate_business_rules(df)
    assert result["valid"] is False


# ---------------------------------------------------------------------------
# Parsing defensivo en pipeline completo
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_montos_como_strings_son_coercidos_y_validados():
    """Caso reportado: montos llegan como strings por casteo en PostgreSQL.
    El validator debe coercer y luego aplicar reglas, sin crashear."""
    df = pd.DataFrame({
        "venta_neta": ["100.5", "-50.0"],   # negativo encubierto en string
        "precio_bruto": ["120", "100"],
        "monto_descuento": ["10", "5"],
    })
    result = await validate_business_rules(df)
    # Debe detectar el monto negativo aunque viniera como string.
    assert result["valid"] is False
    assert result["errors"][0].rule_name == "venta_neta_no_negativa"


# ---------------------------------------------------------------------------
# Short-circuit: Capa 1 corta antes que Capas 2/3
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_short_circuit_capa_1_no_invoca_capa_3():
    """Si Capa 1 falla, Capa 3 (LLM) nunca debe ser invocada — esto es lo
    que protege el budget de latencia para el caso común."""
    df = pd.DataFrame({"venta_neta": [-100.0]})

    with patch.object(validator_module, "_layer3_semantic") as mock_layer3:
        result = await validate_business_rules(df)

    assert result["valid"] is False
    mock_layer3.assert_not_called()


# ---------------------------------------------------------------------------
# Capa 3: política de fallback (Opción C)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_layer3_timeout_no_bloquea_y_marca_partial():
    """Política diferenciada: timeout del LLM permite el resultado pero lo
    marca como sospechoso. NO bloquea el dashboard."""
    df = pd.DataFrame({
        "venta_neta": [100.0],
        "precio_bruto": [120.0],
        "monto_descuento": [20.0],
    })

    async def fake_layer3_timeout(_df):
        return (None, True)  # (no violation, partial=True)

    with patch.object(validator_module, "_layer3_semantic", side_effect=fake_layer3_timeout):
        result = await validate_business_rules(df)

    assert result["valid"] is True
    assert result["partial"] is True
    assert result["errors"] == []


@pytest.mark.asyncio
async def test_layer3_detecta_inconsistencia_bloquea():
    """Si el LLM detecta inconsistencia con confianza, bloqueamos como
    cualquier otra Violation."""
    df = pd.DataFrame({
        "venta_neta": [100.0],
        "precio_bruto": [120.0],
        "monto_descuento": [20.0],
    })

    fake_violation = Violation(
        rule_name="incoherencia_semantica",
        layer="semantic",
        severity="hard",
        user_message="El resultado parece inconsistente con la pregunta original.",
    )

    async def fake_layer3_violation(_df):
        return (fake_violation, False)

    with patch.object(validator_module, "_layer3_semantic", side_effect=fake_layer3_violation):
        result = await validate_business_rules(df)

    assert result["valid"] is False
    assert result["errors"][0].layer == "semantic"


# ---------------------------------------------------------------------------
# Resiliencia: una regla rota no debe tumbar el pipeline
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_regla_que_lanza_excepcion_no_tumba_pipeline():
    """Si una regla está mal escrita y lanza, las otras reglas siguen
    corriendo. Esto evita que un bug en una regla baje el dashboard."""
    df = pd.DataFrame({
        "venta_neta": [100.0],
        "precio_bruto": [120.0],
        "monto_descuento": [20.0],
    })

    def regla_rota(_df):
        raise RuntimeError("bug en una regla")

    fake_rules = [("regla_rota", regla_rota)]
    with patch("app.agents.validator.get_registered_rules", return_value=fake_rules):
        result = await validate_business_rules(df)

    # Pipeline llegó al final sin tumbarse.
    assert result["valid"] is True