import numpy as np
from src.preprocessing import preprocess_image, normalize_landmarks


def test_image_shape_and_range():
    out = preprocess_image(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8))
    assert out.shape == (28, 28, 1) and 0.0 <= out.min() and out.max() <= 1.0


def test_landmarks_translation_and_scale_invariant():
    pts = np.random.rand(21, 3).astype(np.float32)
    a = normalize_landmarks(pts)
    b = normalize_landmarks(pts * 3.0 + 0.5)
    assert a.shape == (63,)
    assert np.allclose(a, b, atol=1e-5)