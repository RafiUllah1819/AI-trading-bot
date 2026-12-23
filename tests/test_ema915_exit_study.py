from types import SimpleNamespace

import pytest

from scripts.compare_ema915_exits import outcome


def bar(opening, low, high, spread=0):
    return SimpleNamespace(open=opening, low=low, high=high, spread=spread)


@pytest.mark.parametrize("sign", [1, -1])
def test_both_levels_hit_assume_stop(sign):
    bars = [bar(100, 100, 100), bar(100, 79, 121)]
    assert outcome(bars, 1, sign, 100, 10, 20, 0.75, 0.05) == (1, -10.05)


def test_breakeven_waits_for_next_bar_and_gap_fills_at_open():
    bars = [bar(100, 100, 100), bar(100, 98, 108)]
    assert outcome(bars, 1, 1, 100, 10, 20, 0.75, 0.05) is None
    bars.append(bar(99, 98, 101))
    assert outcome(bars, 1, 1, 100, 10, 20, 0.75, 0.05) == (2, -1.05)


def test_sell_needs_ask_at_target():
    bars = [bar(100, 100, 100), bar(100, 80, 101, 50)]
    assert outcome(bars, 1, -1, 100, 10, 20, 0, 0.05) is None
    bars.append(bar(82, 79.5, 83, 50))
    assert outcome(bars, 1, -1, 100, 10, 20, 0, 0.05) == (2, 20)
