import pytest
from ms2_benchmark_results import signed


@pytest.mark.parametrize(
    ("x", "text"),
    [(0.08729, "+0.087"), (-0.00051, "-0.001"), (-0.00005, "0.000"), (0.0, "0.000")],
)
def test_signed_rounds_to_three_decimals_without_minus_zero(x, text):
    assert signed(x) == text
