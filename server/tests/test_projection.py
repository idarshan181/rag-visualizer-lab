import numpy as np
import pytest

from app.projection import fit, project


def vecs(n, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 384))


@pytest.mark.parametrize("n", [0, 1, 2])
def test_12_fewer_than_three_vectors_gives_none(n):
    assert fit(vecs(n)) is None


@pytest.mark.parametrize("n", [3, 10])
def test_13_points_and_variances(n):
    v = vecs(n)
    basis = fit(v)
    points = project(basis, v)
    ev = basis.explained_variance
    assert len(points) == n and all(len(p) == 2 for p in points)
    assert len(ev) == 2 and all(0 <= e <= 1 for e in ev) and ev[0] >= ev[1] and sum(ev) <= 1 + 1e-9
    # Each axis's share of variance is its share of the squared distances from the mean.
    total = ((v - v.mean(axis=0)) ** 2).sum()
    assert (np.array(points) ** 2).sum(axis=0) / total == pytest.approx(ev)


def test_13_known_answer_cross_off_origin():
    off = np.full(384, 5.0)
    rows = np.zeros((4, 384))
    rows[0, 0], rows[1, 0], rows[2, 1], rows[3, 1] = 2, -2, 1, -1
    v = off + rows
    basis = fit(v)
    assert basis.explained_variance == pytest.approx([0.8, 0.2])
    assert np.array(project(basis, v)) == pytest.approx(np.array([[2, 0], [-2, 0], [0, 1], [0, -1]]), abs=1e-9)


def test_14_points_on_one_line():
    t = np.arange(1, 8)[:, None]
    ev = fit(t * vecs(1, seed=1)).explained_variance
    assert ev[0] == pytest.approx(1.0) and ev[1] == pytest.approx(0.0, abs=1e-9)


def test_15_projecting_vector_i_gives_point_i():
    v = vecs(6)
    basis = fit(v)
    points = project(basis, v)
    for i in range(6):
        assert project(basis, v[i : i + 1])[0] == pytest.approx(points[i])


def test_16_fitting_twice_is_identical():
    v = vecs(8)
    assert project(fit(v), v) == project(fit(v.copy()), v)


def test_16_each_axis_has_largest_weight_positive():
    v = vecs(8)
    # The mirror image has the same spread but raw SVD returns negated axes.
    for data in (v, 2 * v.mean(axis=0) - v):
        c = fit(data).components
        assert (c[np.arange(2), np.abs(c).argmax(axis=1)] > 0).all()


def test_16_sign_is_stable_when_top_weights_tie():
    # e0, e1 and their midpoint: PC1 weights on dims 0 and 1 tie up to round-off.
    v = np.zeros((3, 384))
    v[0, 0], v[1, 1], v[2, :2] = 1, 1, 0.5
    shuffled = v[[2, 0, 1]]
    assert project(fit(v), v[:1])[0] == pytest.approx(project(fit(shuffled), v[:1])[0], abs=1e-9)


def test_15_points_are_centred_on_the_mean():
    v = vecs(10) + 5.0
    assert np.array(project(fit(v), v)).mean(axis=0) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("n", [3, 4, 5, 7, 400])
def test_17_identical_vectors_no_nan(n):
    v = np.tile(vecs(1, seed=2), (n, 1))
    basis = fit(v)
    assert basis.explained_variance == [0, 0]
    assert np.array(project(basis, v)) == pytest.approx(0, abs=1e-9)
