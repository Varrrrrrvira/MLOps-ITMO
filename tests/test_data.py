import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectraops.data import generate, read_csv, save_csv, split


@pytest.mark.unit
def test_reproducible_data():
    np.testing.assert_array_equal(generate(50, 42, 0.01), generate(50, 42, 0.01))


@pytest.mark.unit
def test_invalid_parameters():
    with pytest.raises(ValueError):
        generate(2, 42, 0.01)


@pytest.mark.property
@given(st.integers(min_value=10, max_value=200))
def test_split_sizes(n):
    data = generate(n, 42, 0.01)
    train, val, test = split(data, 12)
    assert len(train) + len(val) + len(test) == n
    assert all(len(g) > 0 for g in (train, val, test))
    assert len(set(map(tuple, train)) & set(map(tuple, test))) == 0


@pytest.mark.unit
def test_csv(tmp_path):
    p = str(tmp_path / "data.csv")
    original = generate(20, 42, 0.01)
    save_csv(p, original)
    np.testing.assert_allclose(read_csv(p), original, atol=1e-8)
