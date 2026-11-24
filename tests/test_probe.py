import json

import numpy as np
import pytest
import torch

from jevidence import pipeline
from jevidence.pipeline import Jevidence
from jevidence.probe import (PROBES, Probe, features, linear_scores, training_free_theta,
                             weights_sha256)

# H, K of the four base LLMs.
PAPER = {"gemma4-31b": (320, 3), "gemma4-12b": (128, 15), "qwen3.6-27b": (384, 9),
         "qwen3.5-4b": (128, 11)}
# H, K, model of the Jeff 1.1 models: runnable, with their own decision head.
JEFF = {
    "jeff-1.1-large": (320, 11, "jgeuter/Jeff-1.1-Large"),
    "jeff-1.1-medium": (128, 13, "jgeuter/Jeff-1.1-Medium"),
    "jeff-1.1-qwen-27b": (384, 8, "jgeuter/Jeff-1.1-Qwen-27B"),
    "jeff-1.1-qwen-4b": (128, 8, "jgeuter/Jeff-1.1-Qwen-4B"),
}
# H, K, model: probe weights only; this release cannot run these models.
WEIGHTS_ONLY = {
    "decider-flash-v1.3-4b": (128, 6, "perplexity-ai/pplx-decider-flash-v1.3"),
    "d3": (384, 15, "vllm-sr/d3"),
    "basal-omni-1.0-ultra": (320, 1, "Remek/basal-omni-1.0-ultra"),
    "startlux-decision-v1.1-27b": (384, 5, "startlux-models/StartLux-Decision-v1.1-27B-Instant"),
}
SYSTEM_ONE = {**JEFF, **WEIGHTS_ONLY}
RELEASED = sorted(PAPER) + sorted(SYSTEM_ONE)


def no_model_download(*args, **kwargs):
    raise AssertionError("this test must not load or download a model")


def test_features_are_the_readout_and_the_mean_of_the_window():
    # Positions T..T-4, 2 units, 3 heads.
    a = torch.arange(5 * 2 * 3, dtype=torch.float32).reshape(5, 2, 3)
    b = features(a, window=2)
    assert b.shape == (2, 6)
    torch.testing.assert_close(b[:, :3], a[0])
    torch.testing.assert_close(b[:, 3:], (a[1] + a[2]) / 2)
    with pytest.raises(ValueError):
        features(a, window=5)


def test_scores_are_theta_times_features():
    rng = np.random.default_rng(0)
    a = torch.tensor(rng.random((4, 7, 5)), dtype=torch.float32)
    theta = rng.standard_normal(10).astype(np.float32)
    want = features(a, 3).double().numpy() @ theta.astype(np.float64)
    np.testing.assert_allclose(linear_scores(a, 3, theta), want, rtol=1e-12)


def test_training_free_sum_is_a_special_case_of_the_probe():
    a = torch.rand(4, 6, 5, dtype=torch.float64)
    # The mean over T..T-3 of the sum over heads.
    direct = a[:4].mean(0).sum(1).numpy()
    np.testing.assert_allclose(linear_scores(a, 3, training_free_theta(5, 3)), direct, rtol=1e-12)


def test_probe_file_round_trip_and_checksum(tmp_path):
    probe = Probe("tiny", "org/tiny", "0" * 40, (1, 3), 2, 1, np.arange(4, dtype=np.float32))
    probe.save(tmp_path / "r.json")
    again = Probe.load(tmp_path / "r.json")
    assert again.layers == (1, 3) and np.array_equal(again.theta, probe.theta)
    spec = json.loads((tmp_path / "r.json").read_text())
    spec["theta"][0] = 1.0
    (tmp_path / "r.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="checksum"):
        Probe.load(tmp_path / "r.json")


def test_the_runnable_flag_round_trips_and_is_written_only_when_false(tmp_path):
    probe = Probe("tiny", "org/tiny", "0" * 40, (1, 3), 2, 1, np.arange(4, dtype=np.float32),
                  runnable=False)
    probe.save(tmp_path / "off.json")
    assert json.loads((tmp_path / "off.json").read_text())["runnable"] is False
    assert Probe.load(tmp_path / "off.json").runnable is False
    on = Probe("tiny", "org/tiny", "0" * 40, (1, 3), 2, 1, np.arange(4, dtype=np.float32))
    on.save(tmp_path / "on.json")
    assert "runnable" not in json.loads((tmp_path / "on.json").read_text())
    assert Probe.load(tmp_path / "on.json").runnable is True
    spec = json.loads((tmp_path / "off.json").read_text())
    spec["runnable"] = "no"
    (tmp_path / "off.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="runnable"):
        Probe.load(tmp_path / "off.json")


def test_the_released_probe_files_are_the_four_base_llms_and_the_system_one_models():
    assert sorted(path.stem for path in PROBES.glob("*.json")) == sorted(RELEASED)


@pytest.mark.parametrize("name", RELEASED)
def test_released_probes_match_the_paper_specification(name):
    # By name, from the package.
    probe = Probe.load(name)
    spec = json.loads((PROBES / f"{name}.json").read_text())
    heads, window = PAPER[name] if name in PAPER else SYSTEM_ONE[name][:2]
    assert (probe.heads, probe.window, probe.theta.shape) == (heads, window, (2 * heads,))
    assert (spec["heads"], spec["window"], spec["name"]) == (heads, window, name)
    assert len(probe.revision) == 40 and weights_sha256(probe.theta) == spec["theta_sha256"]
    assert probe.runnable == (name not in WEIGHTS_ONLY)
    assert probe.decision_head == (name in JEFF)
    if name in SYSTEM_ONE:
        assert probe.hf_id == SYSTEM_ONE[name][2]


def test_saving_a_released_probe_reproduces_its_file_byte_for_byte(tmp_path):
    for name in RELEASED:
        Probe.load(name).save(tmp_path / f"{name}.json")
        saved = (tmp_path / f"{name}.json").read_bytes()
        assert saved == (PROBES / f"{name}.json").read_bytes(), name


@pytest.mark.parametrize("name", sorted(WEIGHTS_ONLY))
def test_jevidence_load_refuses_the_weights_only_models_without_loading_them(name, monkeypatch):
    monkeypatch.setattr(pipeline.DecisionModel, "load", no_model_download)
    with pytest.raises(NotImplementedError) as refused:
        Jevidence.load(name)
    message = str(refused.value)
    assert message == (f"the probe weights for {WEIGHTS_ONLY[name][2]} are included, but this "
                       "release cannot load that model yet; see the Models section of the README")
    # The weights stay available.
    assert Probe.load(name).theta.shape == (2 * WEIGHTS_ONLY[name][0],)


def test_jevidence_load_passes_the_runnable_probes_to_the_model_loader(monkeypatch):
    class Loading(Exception):
        pass

    def loading(hf_id, revision, *args, **kwargs):
        raise Loading(hf_id)

    monkeypatch.setattr(pipeline.DecisionModel, "load", loading)
    for name in sorted(PAPER) + sorted(JEFF):
        with pytest.raises(Loading):
            Jevidence.load(name)
