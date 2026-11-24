import torch

import tiny
from jevidence.attention import UnitAttention, global_heads


def test_global_layers_are_the_full_attention_layers():
    assert global_heads(tiny.model().config) == ([1, 3], 8)


def test_captured_unit_attention_equals_eager_attention():
    """A_t[j, h] from the SDPA pass equals the eager attention weights summed over each unit's tokens."""
    model = tiny.model()
    torch.manual_seed(1)
    ids = torch.randint(0, 100, (40,)).tolist()
    token_unit = torch.tensor([-1] * 5 + [0] * 10 + [1] * 12 + [2] * 8 + [-1] * 5)
    last = len(ids) - 1
    positions = [last - d for d in range(4)]
    with torch.no_grad(), UnitAttention([1, 3], positions, token_unit, 3) as capture:
        sdpa_logits = model(torch.tensor([ids])).logits
    got = capture.result()                                                       # [4 positions, 3 units, 8 heads]
    eager = tiny.eager_attention(model, ids)
    onehot = torch.nn.functional.one_hot(token_unit.clamp(min=0), 3).float() * (token_unit >= 0)[:, None]
    want = torch.cat([eager[layer][:, positions] @ onehot for layer in (1, 3)]).permute(1, 2, 0)
    assert got.shape == (4, 3, 8)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    with torch.no_grad():                                                        # the capture leaves the pass intact
        torch.testing.assert_close(model(torch.tensor([ids])).logits, sdpa_logits, rtol=0, atol=0)
