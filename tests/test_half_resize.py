"""Video resizing must match independent OpenCV calls at frame boundaries."""

import numpy as np
import pytest
import trainingsample as tsr


@pytest.mark.parametrize(
    "shape,target",
    [
        ((30, 224, 224, 3), (112, 112)),
        ((3, 6, 34, 3), (17, 3)),
        ((4, 2, 2, 3), (1, 1)),
        ((3, 7, 34, 3), (17, 3)),
        ((3, 6, 35, 3), (17, 3)),
        ((3, 6, 34, 3), (17, 9)),
    ],
)
def test_video_resize_matches_independent_frames(shape, target):
    video = np.random.default_rng(42).integers(256, size=shape, dtype=np.uint8)
    clips = [video, video[::-1], video[::2]]
    results = tsr.batch_resize_videos(clips, [target] * len(clips))
    expected = np.stack([tsr.resize_bilinear_opencv(frame, *target) for frame in video])
    references = [expected, expected[::-1], expected[::2]]
    for actual, reference in zip(results, references, strict=True):
        assert actual.dtype == reference.dtype
        np.testing.assert_array_equal(actual, reference)
