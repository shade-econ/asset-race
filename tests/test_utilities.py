import numpy as np
import pytest

import utilities as util


@pytest.mark.parametrize("f, x, i, expected", [
    (lambda x: np.sum(x**2), np.array([1.0, -2.0]), 0, 2.0),   # df/dx0 = 2*x0 = 2.0
    (lambda x: np.sum(x**2), np.array([1.0, -2.0]), 1, -4.0),  # df/dx1 = 2*x1 = -4.0
    (lambda x: np.prod(x), np.array([3.0, 4.0]), 0, 4.0),      # df/dx0 = x1 = 4.0
    (lambda x: np.sum(np.sin(x)), np.array([0.0, np.pi/2]), 0, 1.0),  # df/dx0 = cos(0) = 1
    (lambda x: np.sum(np.sin(x)), np.array([0.0, np.pi/2]), 1, 0.0),  # df/dx1 = cos(pi/2) = 0
])
def test_num_diff(f, x, i, expected):
    result = util.num_diff(f, x, i)
    np.testing.assert_allclose(result, expected, atol=1E-10, rtol=1E-10)


@pytest.mark.parametrize("f, xs, dx, k, o, expected", [
    (lambda x: x**2, {'x': 3.0}, 1.0, 'x', None, 6.0),
    (lambda x: np.sum(x**2), {'x': np.array([1.0, 2.0])}, np.array([0.0, 1.0]), 'x', None, 4.0),
    (lambda x: {'y': x**3, 'z': x}, {'x': 2.0}, 1.0, 'x', 'y', 12.0),
])
def test_num_diff_advanced(f, xs, dx, k, o, expected):
    result = util.num_diff_advanced(f, xs, dx, k, o)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)


def test_nonlinear_decomp():
    # use that in exp(sum log) case, contributions are proportional to log shares
    # do this with one separable 
    f = lambda x: np.exp(x[:-1].sum()) + 2*np.sin(x[-1])
    np.random.seed(6123)
    x0 = 2*np.random.rand(10)
    x1 = 2*np.random.rand(10)
    expected = np.empty(len(x0))
    expected[:-1] = (np.exp(x1[:-1].sum()) - np.exp(x0[:-1].sum())) * (x1[:-1] - x0[:-1]) / (x1[:-1] - x0[:-1]).sum()
    expected[-1] = 2*(np.sin(x1[-1]) - np.sin(x0[-1]))
    contributions = util.nonlinear_decomp(f, x0, x1)
    np.testing.assert_allclose(contributions, expected, atol=1E-8, rtol=1E-8)
