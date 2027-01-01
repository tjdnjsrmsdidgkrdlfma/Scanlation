"""comic-text-and-bubble-detector tests. The decode tests feed canned model output;
the smoke test is skipped unless onnxruntime AND the weights are present. Install the
weights first (tools/install.py comic-text-and-bubble-detector or POST /install_plugins/
{"comic-text-and-bubble-detector": true}).

    python -m tests.test_comic_text_and_bubble_detector
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np
from PIL import Image


def _available() -> bool:
    if importlib.util.find_spec("onnxruntime") is None:
        return False
    from scanlation_comic_text_and_bubble_detector.plugin import ComicTextAndBubbleDetector

    return ComicTextAndBubbleDetector().is_installed()


def test_comic_text_and_bubble_detector_runs_without_crashing():
    if not _available():
        return "SKIP: onnxruntime or comic-text-and-bubble-detector weights not present"
    from scanlation_comic_text_and_bubble_detector.plugin import ComicTextAndBubbleDetector

    detector = ComicTextAndBubbleDetector()
    detector.load()
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
    img = Image.new("RGB", (800, 1200), (255, 255, 255))
    regions = detector.detect(img, {})
    assert isinstance(regions, list)
    for r in regions:
        assert r.polygon.shape == (4, 2)


def test_size_floor_ships_off():
    """min_area/min_side exist for the noise confidence cannot reach, but ship at 0
    so detection is unchanged until someone turns them on. Schema-only — no weights."""
    import os

    if os.environ.get("SCANLATION_DETECT_MIN_AREA") or os.environ.get("SCANLATION_DETECT_MIN_SIDE"):
        return "SKIP: size floor overridden by env"
    from scanlation_comic_text_and_bubble_detector.plugin import ComicTextAndBubbleDetector

    schema = ComicTextAndBubbleDetector.OPTION_SCHEMA
    resolved = ComicTextAndBubbleDetector().resolve_options({})
    for key in ("min_area", "min_side"):
        assert schema[key]["type"] is int
        assert schema[key]["default"] == 0
        assert resolved[key] == 0


class _CannedSession:
    """Answers with fixed detections and keeps what it was asked."""

    def __init__(self, labels, boxes, scores):
        self._out = [np.array([labels]), np.array([boxes], dtype=np.float32), np.array([scores], dtype=np.float32)]

    def run(self, names, inputs):
        assert names == ["labels", "boxes", "scores"]
        self.inputs = inputs
        return self._out


def _canned(labels, boxes, scores):
    from scanlation_comic_text_and_bubble_detector.plugin import ComicTextAndBubbleDetector

    detector = ComicTextAndBubbleDetector()
    detector._session = _CannedSession(labels, boxes, scores)
    return detector


def test_page_goes_in_as_the_export_expects():
    detector = _canned([], np.zeros((0, 4)), [])
    assert detector.detect(Image.new("L", (300, 900), 255), {}) == []
    sent = detector._session.inputs
    assert sent["images"].shape == (1, 3, 640, 640) and sent["images"].dtype == np.float32
    assert sent["images"].max() == 1.0
    assert sent["orig_target_sizes"].tolist() == [[300, 900]]  # (width, height)


def test_output_becomes_text_regions():
    """The bubble container and anything under conf go; the text boxes stay, best first."""
    boxes = [[0, 0, 200, 200], [20, 20, 60, 160], [300, 300, 400, 320], [500, 500, 540, 540]]
    detector = _canned([0, 1, 2, 2], boxes, [0.95, 0.9, 0.35, 0.1])
    regions = detector.detect(Image.new("RGB", (800, 1200)), {})
    assert [r.label for r in regions] == ["text_bubble", "text_free"]
    assert [tuple(int(v) for v in r.bbox) for r in regions] == [(20, 20, 60, 160), (300, 300, 400, 320)]
    assert len(detector.detect(Image.new("RGB", (800, 1200)), {"conf": 0.05})) == 3


TESTS = [
    test_page_goes_in_as_the_export_expects,
    test_output_becomes_text_regions,
    test_size_floor_ships_off,
    test_comic_text_and_bubble_detector_runs_without_crashing,
]

if __name__ == "__main__":
    import sys

    from scanlation_sdk.testing import run

    sys.exit(run(TESTS, "test_comic_text_and_bubble_detector"))
