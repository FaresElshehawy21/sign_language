import pytest
from src.stabilizer import Stabilizer


def test_needs_min_votes():
    s = Stabilizer(7, 5)
    assert [s.update("A")[0] for _ in range(4)] == [None] * 4
    assert s.update("A")[0] == "A"


def test_single_glitch_does_not_flicker():
    s = Stabilizer(7, 5)
    for _ in range(7):
        s.update("A")
    assert s.update("B")[0] == "A"       # one wrong frame
    assert s.update(None)[0] == "A"      # one missed frame


def test_changes_after_enough_new_votes():
    s = Stabilizer(7, 5)
    for _ in range(7):
        s.update("A")
    out = None
    for _ in range(7):
        out = s.update("B")[0]
    assert out == "B"


def test_none_never_wins():
    s = Stabilizer(7, 5)
    assert all(s.update(None)[0] is None for _ in range(10))


def test_reset():
    s = Stabilizer(7, 5)
    for _ in range(7):
        s.update("A")
    s.reset()
    assert s.update("A")[0] is None


@pytest.mark.parametrize("window,votes", [(7, 3), (7, 8), (4, 2)])
def test_invalid_parameters(window, votes):
    with pytest.raises(ValueError):
        Stabilizer(window, votes)