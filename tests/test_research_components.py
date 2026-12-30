"""Software-only fixtures. These arrays are not experimental observations."""
import numpy as np
import pytest

from modules import intent_features as features
from modules.body_language import compute_pose_features, features_to_vector, zero_vector
from train_intent import build_net
from scripts.generate_figures import calculate


def test_kinematics_backward_differences_and_reset():
    boxes = [[0, 0, 10, 10], [10, 0, 10, 10], [30, 0, 10, 10], [50, 0, 10, 10]]
    out = features.compute_kinematics(boxes, 100, 100, [0, 3, 6, 12], 3)
    np.testing.assert_allclose(out[:, 4], [0, .1, .2, 0], atol=1e-6)
    np.testing.assert_allclose(out[:, 6], [0, .1, .1, 0], atol=1e-6)
    assert out.shape == (4, 8)


def test_invalid_window_geometry():
    with pytest.raises(ValueError):
        features.make_windows(np.zeros((4, 18)), np.zeros(4), 0, 1)
    with pytest.raises(ValueError):
        features.make_windows(np.zeros((4, 18)), np.zeros(3), 2, 1)


def test_horizon_excludes_current_crossing_and_unknown():
    x = np.zeros((9, 20), dtype=np.float32)
    y = np.array([0, 0, 0, 1, 1, 0, -1, 0, 0])
    windows, labels, ends = features.make_windows(x, y, 2, 2)
    assert ends == [1, 2]
    assert labels == [1, 1]
    assert all(w.shape == (2, 20) for w in windows)


def test_missing_pose_is_finite():
    points = np.zeros((17, 2), dtype=np.float32)
    conf = np.zeros(17, dtype=np.float32)
    result = compute_pose_features(points, conf, [0, 0, 20, 40])
    vector = features_to_vector(result)
    assert vector.shape == (10,)
    assert np.isfinite(vector).all()
    np.testing.assert_array_equal(zero_vector(), np.zeros(10))


@pytest.mark.parametrize("dim", [8, 10, 18])
def test_lstm_output_shape(dim):
    import torch
    net = build_net(dim, 8).eval()
    with torch.no_grad():
        assert net(torch.zeros(3, 16, dim)).shape == (3,)


def test_metric_counts_use_recorded_threshold():
    records = {i: (1, y, p, .6) for i, (y, p) in
               enumerate([(0, .1), (0, .7), (1, .8), (1, .4)])}
    result = calculate(records)
    assert [result[k] for k in ("TP", "TN", "FP", "FN")] == [1, 1, 1, 1]
    assert result["f1"] == pytest.approx(.5)
