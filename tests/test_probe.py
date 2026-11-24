import json

import numpy as np
import pytest
import torch

from jevidence.probe import PROBES, Probe, features, linear_scores, training_free_theta, weights_sha256

PAPER = {"gemma4-31b": (320, 3), "gemma4-12b": (128, 15), "qwen3.6-27b": (384, 9), "qwen3.5-4b": (128, 11)}  # H, K


def test_features_are_the_readout_and_the_mean_of_the_window():
    a = torch.arange(5 * 2 * 3, dtype=torch.float32).reshape(5, 2, 3)          # positions T..T-4, 2 units, 3 heads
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
    direct = a[:4].mean(0).sum(1).numpy()                                        # mean over T..T-3, sum over heads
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


@pytest.mark.parametrize("name", sorted(PAPER))
def test_released_probes_match_the_paper_specification(name):
    probe = Probe.load(name)                                                     # by name, from the package
    heads, window = PAPER[name]
    assert (probe.heads, probe.window, probe.theta.shape) == (heads, window, (2 * heads,))
    assert len(probe.revision) == 40 and weights_sha256(probe.theta) == json.loads(
        (PROBES / f"{name}.json").read_text())["theta_sha256"]
