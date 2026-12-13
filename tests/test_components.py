import numpy as np
import pytest

from yeet.vision.components import (
    connected_components,
    connected_components_bfs,
)

IMPLEMENTATIONS = [
    connected_components,
    connected_components_bfs,
]


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_empty_foreground(implementation):
    mask = np.zeros((10, 10), dtype=np.uint8)

    result = implementation(mask)

    assert result.count == 0
    assert np.all(result.labels == 0)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_full_foreground(implementation):
    mask = np.full((10, 10), 255, dtype=np.uint8)

    result = implementation(mask)

    assert result.count == 1

    component = result.components[0]

    assert component.area == 100
    assert component.bbox == (0, 0, 10, 10)
    assert component.center == (4.5, 4.5)
    assert component.fill_ratio == 1.0
    assert component.aspect_ratio == 1.0


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_single_pixel(implementation):
    mask = np.zeros((10, 10), dtype=np.uint8)

    mask[3, 4] = 255

    result = implementation(mask)

    assert result.count == 1

    component = result.components[0]

    assert component.area == 1
    assert component.bbox == (4, 3, 1, 1)
    assert component.center == (4.0, 3.0)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_separate_components(implementation):
    mask = np.zeros((20, 20), dtype=np.uint8)

    mask[2:5, 2:5] = 255
    mask[10:15, 10:15] = 255

    result = implementation(mask)

    assert result.count == 2

    areas = sorted(component.area for component in result.components)

    assert areas == [9, 25]


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "connectivity,expected",
    [(4, 2), (8, 1)],
)
def test_diagonal_connectivity(
    implementation,
    connectivity,
    expected,
):
    mask = np.array(
        [
            [255, 0],
            [0, 255],
        ],
        dtype=np.uint8,
    )

    result = implementation(mask, connectivity)

    assert result.count == expected


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_rectangle_properties(implementation):
    mask = np.zeros((20, 20), dtype=np.uint8)

    mask[4:8, 5:13] = 255

    component = implementation(mask).components[0]

    assert component.area == 32
    assert component.bbox == (5, 4, 8, 4)
    assert component.center == (8.5, 5.5)
    assert component.aspect_ratio == 2.0
    assert component.fill_ratio == 1.0


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_hollow_component(implementation):
    mask = np.zeros((10, 10), dtype=np.uint8)

    mask[2:7, 2:7] = 255
    mask[3:6, 3:6] = 0

    component = implementation(mask).components[0]

    assert component.area == 16
    assert component.bbox == (2, 2, 5, 5)
    assert component.fill_ratio == pytest.approx(16 / 25)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_input_not_modified(implementation):
    mask = np.zeros((10, 10), dtype=np.uint8)

    mask[2:5, 2:5] = 255

    original = mask.copy()

    implementation(mask)

    np.testing.assert_array_equal(mask, original)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("connectivity", [0, 3, 6, 9])
def test_invalid_connectivity(
    implementation,
    connectivity,
):
    mask = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError):
        implementation(mask, connectivity)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("connectivity", [True, 4.0, None])
def test_invalid_connectivity_type(
    implementation,
    connectivity,
):
    mask = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(TypeError):
        implementation(mask, connectivity)


def canonical_labels(labels):
    _, first, inverse = np.unique(
        labels.ravel(),
        return_index=True,
        return_inverse=True,
    )

    mapping = np.argsort(np.argsort(first))

    return mapping[inverse].reshape(labels.shape)


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("density", [0.1, 0.3, 0.7, 0.9])
def test_against_opencv(connectivity, density):
    rng = np.random.default_rng(42)

    mask = (rng.random((64, 64)) < density).astype(np.uint8) * 255

    actual = connected_components_bfs(
        mask,
        connectivity,
    )

    expected = connected_components(
        mask,
        connectivity,
    )

    assert actual.count == expected.count

    np.testing.assert_array_equal(
        canonical_labels(actual.labels),
        canonical_labels(expected.labels),
    )

    actual_components = sorted(
        actual.components,
        key=lambda c: c.bbox,
    )

    expected_components = sorted(
        expected.components,
        key=lambda c: c.bbox,
    )

    for a, b in zip(
        actual_components,
        expected_components,
        strict=True,
    ):
        assert a.bbox == b.bbox
        assert a.area == b.area

        np.testing.assert_allclose(
            a.center,
            b.center,
            atol=1e-10,
        )
