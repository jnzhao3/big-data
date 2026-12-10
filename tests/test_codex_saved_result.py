"""A proposed schema edit must be persisted before it can appear in the final table."""
import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from hbench.data import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "experiments" / "codex_agent"))
import saved_result


@pytest.mark.parametrize("silent_noop", [False, True])
def test_render_only_after_readback(tmp_path, monkeypatch, silent_noop):
    source = tmp_path / "source.csv"
    source.write_text("Tumor/Normal,BMI,Extra\n")
    rows = [{"source": "Extra", "target": None, "similarity": 0},
            {"source": "Tumor/Normal", "target": "tissue_type", "similarity": 0.94},
            {"source": "BMI", "target": "bmi", "similarity": 0.99}]
    before = {"Tumor/Normal": "tumor_grade", "BMI": "bmi", "Extra": "race"}
    after = {"Tumor/Normal": "tissue_type", "BMI": "bmi", "Extra": None}
    snapshot = {"span_id": "mcp:5", "schema_matching_results_sha256": "saved"}
    readback = Mock(side_effect=[(snapshot, before), (snapshot, before if silent_noop else after)])
    monkeypatch.setattr(saved_result, "_snapshot", readback)
    session = SimpleNamespace(call_tool=AsyncMock(return_value=SimpleNamespace(isError=False)))
    log = Mock()
    call = saved_result.finalize(session, log, source, json.dumps({"rows": rows}))
    if silent_noop:
        with pytest.raises(RuntimeError, match="and saved BDI-Kit mapping differ"):
            asyncio.run(call)
        assert [c.args[0] for c in log.write_file.call_args_list] == ["write_plan.json"]
        return
    table, audit = asyncio.run(call)
    assert [c.args[1]["new_target_attribute"] for c in session.call_tool.await_args_list] == ["tissue_type", ""]
    assert audit["n_sources"] == 3 and audit["mismatch_rows"] == 0
    assert audit["final_llm_calls"] == 0
    assert table.splitlines()[2:] == ["| Tumor/Normal | tissue_type |", "| BMI | bmi |", "| Extra | — |"]
    payload = dict(c.args for c in log.write_file.call_args_list)["saved_result.json"]
    assert len(payload.encode()) == audit["final_input_bytes"]


def test_reject_entire_invalid_plan_before_writing(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("Age,BMI\n")
    session = SimpleNamespace(call_tool=AsyncMock())
    plan = {"rows": [{"source": "Age", "target": "age_at_index", "similarity": 0.9},
                     {"source": "BMI", "target": "unknown_gdc_target", "similarity": 0.9}]}
    with pytest.raises(saved_result.PlanError, match="Unknown GDC target"):
        asyncio.run(saved_result.finalize(session, Mock(), source, json.dumps(plan)))
    session.call_tool.assert_not_awaited()
