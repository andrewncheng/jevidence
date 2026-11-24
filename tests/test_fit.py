import numpy as np
import torch

from jevidence.fit import Questions, fit, pearson, selection_criterion


HIDDEN = np.array([2.0, -0.1, 5.0, 0.0, 0.3, -1.0])


def synthetic(n_questions: int, seed: int) -> Questions:
    """Drops that a hidden linear probe explains up to noise; two groups of questions (like the
    two data sources)."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(3, 12, n_questions)
    features = rng.gamma(1.0, 1.0, (sizes.sum(), 6)) * np.array([1.0, 10.0, 0.1, 1.0, 5.0, 0.5])
    drops = features @ HIDDEN * 0.01 + rng.normal(0, 0.01, sizes.sum())
    groups = (np.arange(n_questions) % 2)
    return Questions(torch.tensor(features, dtype=torch.float32),
                     torch.tensor(drops, dtype=torch.float32), torch.tensor(sizes),
                     torch.tensor(groups))


def test_pearson_per_question():
    drops = torch.tensor([1.0, 2.0, 3.0, 1.0, 1.0])
    q = Questions(torch.zeros(5, 1), drops, torch.tensor([3, 2]), torch.zeros(2))
    r = pearson(q, torch.tensor([2.0, 4.0, 6.0, 5.0, 5.0]))
    # Equal scores give 0.
    torch.testing.assert_close(r, torch.tensor([1.0, 0.0]))


def test_selection_criterion():
    drops = torch.tensor([0.5, 0.25, 0.01, 0.02])
    q = Questions(torch.zeros(4, 1), drops, torch.tensor([2, 2]), torch.tensor([0, 1]))
    # The second question is not informative.
    assert selection_criterion(q, torch.tensor([0.0, 1.0, 1.0, 0.0])) == 0.5


def test_fit_recovers_a_linear_probe_and_is_deterministic():
    train, dev = synthetic(400, 0), synthetic(100, 1)
    theta, log = fit(train, dev)
    start = selection_criterion(dev, dev.features.sum(1))
    assert log["criterion"] >= start and log["criterion"] > 0.9
    best = pearson(dev, dev.features @ torch.tensor(HIDDEN, dtype=torch.float32)).mean()
    assert pearson(dev, dev.features @ torch.tensor(theta)).mean() > best - 0.01
    again, _ = fit(train, dev)
    assert np.array_equal(theta, again)
