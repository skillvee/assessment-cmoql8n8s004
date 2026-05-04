"""Tests del Orchestrator — bloqueo a UI cuando el validator falla."""
from unittest.mock import patch

import pandas as pd
import pytest

from app.agents.orchestrator import Orchestrator
from app.agents.rules import Violation


@pytest.mark.asyncio
async def test_orchestrator_devuelve_error_si_validation_falla():
    """Cuando el dispatcher reporta passed=False, el orquestador NO devuelve
    el dataset — devuelve un error con user_message para Chainlit."""
    fake_violation = Violation(
        rule_name="venta_neta_no_negativa",
        layer="deterministic",
        severity="hard",
        user_message="El reporte contiene montos negativos, lo cual no es válido.",
    )

    fake_validator_results = [{
        "validator": "business_rules_validator",
        "passed": False,
        "errors": [fake_violation],
    }]

    orch = Orchestrator()

    # Mockear query_agent para no depender de su stub, y dispatcher para
    # inyectar el resultado de validación.
    with patch.object(orch.query_agent, "execute") as mock_execute, \
         patch("app.agents.orchestrator.dispatcher.run_validators",
               return_value=fake_validator_results):
        mock_execute.return_value = {
            "success": True,
            "data": pd.DataFrame({"venta_neta": [-100]}),
            "metadata": {},
        }
        result = await orch.process_request("dame ventas del Q1")

    assert result["status"] == "error"
    assert result["error_code"] == "VALIDATION_FAILED"
    assert result["message"] == fake_violation.user_message
    assert "data" not in result  # el dataset NO debe llegar a UI


@pytest.mark.asyncio
async def test_orchestrator_devuelve_data_cuando_validation_pasa():
    fake_validator_results = [{
        "validator": "business_rules_validator",
        "passed": True,
        "errors": [],
    }]

    orch = Orchestrator()
    test_df = pd.DataFrame({"venta_neta": [100, 200]})

    with patch.object(orch.query_agent, "execute") as mock_execute, \
         patch("app.agents.orchestrator.dispatcher.run_validators",
               return_value=fake_validator_results):
        mock_execute.return_value = {
            "success": True,
            "data": test_df,
            "metadata": {"source": "stub"},
        }
        result = await orch.process_request("dame ventas")

    assert result["status"] == "success"
    assert "data" in result


@pytest.mark.asyncio
async def test_orchestrator_usa_mensaje_generico_si_no_hay_user_message():
    """Si una excepción no manejada llegó al dispatcher, errors viene como
    [str(e)]. Usamos el mensaje genérico en ese caso."""
    fake_validator_results = [{
        "validator": "business_rules_validator",
        "passed": False,
        "errors": ["RuntimeError: oops"],  # no es Violation
    }]

    orch = Orchestrator()

    with patch.object(orch.query_agent, "execute") as mock_execute, \
         patch("app.agents.orchestrator.dispatcher.run_validators",
               return_value=fake_validator_results):
        mock_execute.return_value = {
            "success": True,
            "data": pd.DataFrame({"a": [1]}),
            "metadata": {},
        }
        result = await orch.process_request("query")

    assert result["status"] == "error"
    assert "datos inconsistentes" in result["message"]