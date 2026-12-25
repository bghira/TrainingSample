"""Regression coverage for the OpenCV image batch resize paths."""

import numpy as np
import pytest
import trainingsample as tsr


@pytest.mark.parametrize("copies", [1, 2])
def test_mixed_batch_matches_individual_resizes_in_input_order(copies):
    rng = np.random.default_rng(43)
    # Exercise both sides of the mixed-core linear resize threshold.
    shapes = [(127, 291), (333, 222), (225, 223), (479, 641), (101, 99)] * copies
    images = [rng.integers(256, size=(*shape, 3), dtype=np.uint8) for shape in shapes]
    sizes = [(224, 224), (235, 199), (223, 225), (224, 224), (192, 251)] * copies
    results = tsr.batch_resize_images(images, sizes)
    for image, size, result in zip(images, sizes, results, strict=True):
        expected = tsr.batch_resize_images([image], [size])[0]
        np.testing.assert_array_equal(result, expected)
        assert not np.shares_memory(result, image)


@pytest.mark.parametrize("count", [4, 8])
def test_batch_resize_propagates_image_validation_errors(count):
    rgb = np.zeros((257, 259, 3), dtype=np.uint8)
    images = [rgb] * count
    images[-2] = rgb[:, ::-1]
    with pytest.raises(ValueError, match="not contiguous"):
        tsr.batch_resize_images(images, [(224, 224)] * len(images))


def test_same_size_resize_still_validates_input():
    rgba = np.zeros((11, 13, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="3-channel RGB"):
        tsr.batch_resize_images([rgba], [(13, 11)])
    rgb = np.zeros((11, 13, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="not contiguous"):
        tsr.batch_resize_images([rgb[:, ::-1]], [(13, 11)])
