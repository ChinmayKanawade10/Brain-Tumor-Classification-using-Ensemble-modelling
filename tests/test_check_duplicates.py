import cv2
import numpy as np

from check_duplicates import THRESHOLD, nearest


def scans(seed, n):
    """Smooth random images, which resemble each other more than noise does."""
    rng = np.random.default_rng(seed)
    return [cv2.resize(rng.integers(0, 256, (12, 12), np.uint8), (256, 256), interpolation=cv2.INTER_CUBIC) for _ in range(n)]


def test_changed_copies_are_found_with_their_original():
    training = scans(0, 30)
    copies = [
        training[4],
        cv2.convertScaleAbs(training[9], alpha=0.6, beta=20),                                      # brightness
        cv2.resize(training[17], (180, 180)),                                                      # size
        cv2.imdecode(cv2.imencode(".jpg", training[25], [cv2.IMWRITE_JPEG_QUALITY, 40])[1], 0),    # compression
    ]
    position, similarity = nearest(copies, training)
    assert position.tolist() == [4, 9, 17, 25]
    assert (similarity >= THRESHOLD).all()


def test_different_scans_are_not_called_copies():
    _, similarity = nearest(scans(1, 30), scans(0, 30))
    assert (similarity < THRESHOLD).all()


def test_an_empty_scan_does_not_match_everything():
    _, similarity = nearest([np.zeros((256, 256), np.uint8)], scans(0, 5))
    assert (similarity < THRESHOLD).all()
