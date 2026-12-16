import itertools

import torch

from lighttts.models.alignment import generate_path, maximum_path, sequence_mask


def best_path_brute_force(value: torch.Tensor) -> torch.Tensor:
    """Try every way to split the frames into one run per symbol, in order."""
    t_x, t_y = value.shape
    best, best_path = None, None
    for cuts in itertools.combinations(range(1, t_y), t_x - 1):
        bounds = (0, *cuts, t_y)
        path = torch.zeros(t_x, t_y)
        for x in range(t_x):
            path[x, bounds[x]:bounds[x + 1]] = 1
        score = (value * path).sum()
        if best is None or score > best:
            best, best_path = score, path
    return best_path


def test_matches_brute_force_on_random_scores():
    g = torch.Generator().manual_seed(0)
    for t_x, t_y in [(1, 4), (3, 3), (3, 7), (4, 9), (5, 8)]:
        for _ in range(5):
            value = torch.randn(t_x, t_y, generator=g)
            path = maximum_path(value[None], torch.ones(1, t_x, t_y))[0]
            assert torch.equal(path, best_path_brute_force(value)), (t_x, t_y)


def test_padding_is_ignored_and_every_symbol_gets_a_frame():
    value = torch.randn(2, 5, 12)
    mask = torch.zeros(2, 5, 12)
    mask[0, :5, :12] = 1
    mask[1, :3, :7] = 1
    path = maximum_path(value, mask)
    assert path[1, 3:].sum() == 0 and path[1, :, 7:].sum() == 0
    assert torch.equal(path.sum(1), mask[:, 0, :])  # each real frame belongs to one symbol
    assert (path[0].sum(1) >= 1).all() and (path[1, :3].sum(1) >= 1).all()


def test_generate_path_expands_durations():
    durations = torch.tensor([[2, 1, 3]])
    mask = torch.ones(1, 3, 6)
    expected = torch.tensor([[[1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]]])
    assert torch.equal(generate_path(durations, mask), expected.float())


def test_sequence_mask():
    assert sequence_mask(torch.tensor([1, 3]), 4).tolist() == [[True, False, False, False],
                                                               [True, True, True, False]]
