"""Tests for the LLM-assisted experiment setup layer."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from SearchLibrium.llm import (
    DataRoles,
    ExperimentAssistant,
    LLMClient,
    LLMConfig,
    find_local_models,
    infer_data_roles,
    profile_frame,
    read_table,
)


def _make_long_choice_csv(path, n=260, j=3, seed=4):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        x = rng.normal(size=(j, 2))
        u = x @ np.array([-0.8, 0.5])
        u[1] += 0.3
        u[2] -= 0.2
        pr = np.exp(u - u.max())
        pr /= pr.sum()
        chosen = int(rng.choice(j, p=pr))
        income = float(rng.normal(50, 10))
        age = float(rng.integers(18, 75))
        for a in range(j):
            rows.append({
                "case": i,
                "alt": a + 1,
                "chosen": int(a == chosen),
                "x1": x[a, 0],
                "x2": x[a, 1],
                "asc2": float(a == 1),
                "asc3": float(a == 2),
                "income": income,
                "age": age,
            })
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture()
def csv_path(tmp_path):
    path = tmp_path / "choices.csv"
    _make_long_choice_csv(path)
    return path


def test_read_and_infer_roles(csv_path):
    df = read_table(csv_path)
    assert len(df) == 780
    roles = infer_data_roles(df, response="chosen")
    assert isinstance(roles, DataRoles)
    assert roles.response_kind == "choice"
    assert roles.alt_col == "alt"
    assert roles.choice_id == "case"
    assert "x1" in roles.asvars and "x2" in roles.asvars
    assert "asc2" in roles.asvars and "asc3" in roles.asvars
    assert "income" in roles.isvars and "age" in roles.isvars
    assert roles.counts["choice_tasks"] == 260
    assert roles.counts["alternatives"] == 3


def test_profile_summary(csv_path):
    df = read_table(csv_path)
    profile = profile_frame(df, path=str(csv_path))
    assert profile.shape == (780, 9)
    assert "x1" in profile.numeric_summary
    assert "column" in profile.summary()


def test_offline_plan_and_build(csv_path):
    exp = ExperimentAssistant(
        data=csv_path, response="chosen",
        config=LLMConfig(provider="offline"))
    assert exp.client.available is False
    plan = exp.plan()
    assert plan.source == "heuristic"
    assert "multinomial" in plan.models
    assert plan.objectives == [["bic", -1]]
    assert plan.variables["asvars"]
    params = exp.build_parameters(plan)
    assert params.choice_set == [1, 2, 3]
    assert len(params.varnames) >= 4
    assert params.p_val == 0.05


def test_run_and_diagnose(csv_path, tmp_path):
    exp = ExperimentAssistant(
        data=csv_path, response="chosen",
        config=LLMConfig(provider="offline"))
    # allow_random=False keeps the SA's 20 warm-up fits on MNL (~7s, not 20min).
    plan = exp.plan(answers={"p_val": 0.25, "models": ["multinomial"],
                             "allow_random": False})
    sol = exp.run(plan, ctrl=(30, 0.1, 3, 2),
                  output_dir=tmp_path / "runs")
    assert sol is not None
    assert np.isfinite(float(sol.get("bic")))
    issues = exp.diagnose(sol)
    assert isinstance(issues, list)
    revised = exp.revise(issues, plan)
    assert revised is plan


def test_llm_plan_is_validated(csv_path):
    client = LLMClient(LLMConfig(
        provider="openai", api_key="test-key",
        base_url="http://example.invalid/v1/chat/completions"))
    fake = {
        "models": ["multinomial", "not_a_model"],
        "variables": {"asvars": ["x1", "unknown_col"], "isvars": ["income"]},
        "constraints": {
            "force_include": ["x1", "unknown_col"],
            "force_exclude": ["case", "unknown_col"],
            "mutually_exclusive": [["x1", "x2"], ["x1"]],
            "force_random": {"x1": "n", "unknown_col": "n"},
        },
        "objectives": [["aic", -1], ["not_an_objective", -1]],
        "search": {"p_val": 0.1, "allow_random": False},
        "questions": ["Confirm the pruning."],
    }
    client.chat = lambda *a, **k: json.dumps(fake)  # type: ignore[assignment]
    exp = ExperimentAssistant(data=csv_path, response="chosen", client=client)
    plan = exp.plan(use_llm=True)
    assert plan.source.startswith("llm:")
    assert plan.models == ["multinomial"]
    assert "x1" in plan.variables["asvars"]
    assert "unknown_col" not in plan.variables["asvars"]
    assert plan.constraints["force_include"] == ["x1"]
    assert plan.constraints["mutually_exclusive"] == [["x1", "x2"]]
    assert plan.constraints["force_random"] == {"x1": "n"}
    assert plan.objectives == [["aic", -1]]
    assert plan.search["p_val"] == 0.1
    assert plan.questions == ["Confirm the pruning."]


def test_diagnose_empty_solution(csv_path):
    exp = ExperimentAssistant(
        data=csv_path, response="chosen",
        config=LLMConfig(provider="offline"))
    issues = exp.diagnose({
        "converged": False,
        "bic": float("inf"),
        "asvars": [],
        "isvars": [],
        "model": None,
    })
    codes = {issue.code for issue in issues}
    assert "not_converged" in codes
    assert "infinite_objective" in codes
    assert "empty_specification" in codes


def test_local_gguf_config_and_discovery(tmp_path, monkeypatch):
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"fake")
    cfg = LLMConfig(provider="local", model_path=model)
    assert cfg.provider == "local"
    assert cfg.model == "tiny.gguf"
    assert cfg.configured is True
    assert LLMClient(cfg).available is True

    monkeypatch.setenv("SEARCHLIBRIUM_LLM_MODEL_PATH", str(model))
    monkeypatch.delenv("SEARCHLIBRIUM_LLM_PROVIDER", raising=False)
    env_cfg = LLMConfig.from_env()
    assert env_cfg.provider == "local"
    assert env_cfg.model_path == str(model)

    found = find_local_models(tmp_path)
    assert model in found


def test_local_provider_chat_with_fake_llama_backend(tmp_path, monkeypatch):
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"fake")

    class FakeLlama:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {
                "content": json.dumps({"ok": True, "n_messages": len(kwargs["messages"])})
            }}]}

    monkeypatch.setitem(sys.modules, "llama_cpp",
                        type("FakeModule", (), {"Llama": FakeLlama}))
    client = LLMClient(LLMConfig(
        provider="local", model_path=str(model), n_ctx=1024))
    out = json.loads(client.chat([
        {"role": "system", "content": "test"},
        {"role": "user", "content": "hello"},
    ]))
    assert out["ok"] is True
    assert out["n_messages"] == 2

