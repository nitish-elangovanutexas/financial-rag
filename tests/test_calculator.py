import pytest

from metrics import calculate_metric, parse_number


def test_pct_change():
    assert calculate_metric("pct_change", [100, 125])["result"] == pytest.approx(25.0)
    assert calculate_metric("pct_change", [200, 150])["result"] == pytest.approx(-25.0)


def test_pct_change_negative_base_uses_abs():
    assert calculate_metric("pct_change", [-100, -50])["result"] == pytest.approx(50.0)


def test_ratio_sum_mean():
    assert calculate_metric("ratio", [1, 4])["result"] == 0.25
    assert calculate_metric("sum", [1, 2, 3.5])["result"] == 6.5
    assert calculate_metric("mean", [2, 4, 9])["result"] == pytest.approx(5.0)


def test_string_inputs():
    assert parse_number("$1,234.5") == 1234.5
    assert parse_number("(56)") == -56
    assert parse_number("12%") == 12
    assert calculate_metric("pct_change", ["$1,000", "$1,100"])["result"] == pytest.approx(10.0)


@pytest.mark.parametrize("metric,vals", [
    ("pct_change", [0, 5]), ("ratio", [5, 0]), ("pct_change", [1]), ("sum", []), ("median", [1]),
])
def test_errors(metric, vals):
    with pytest.raises(ValueError):
        calculate_metric(metric, vals)


def test_not_a_number():
    with pytest.raises(ValueError):
        parse_number("abc")
