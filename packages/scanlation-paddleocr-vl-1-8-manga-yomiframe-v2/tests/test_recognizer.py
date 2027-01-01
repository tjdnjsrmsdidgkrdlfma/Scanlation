"""Vision request shape, pixel cap and endpoint — HTTP mocked."""
from __future__ import annotations

import base64
import io
import os

from PIL import Image

from scanlation_paddleocr_vl_1_8_manga_yomiframe_v2.plugin import PROMPT, PaddleOcrVlMangaYomiframeRecognizer
from scanlation_sdk.contracts import Region


def _rec(content: str | None = "  こんにちは  "):
    """A recognizer whose _post is faked; rec._captured holds the request body."""
    rec = PaddleOcrVlMangaYomiframeRecognizer()
    rec._captured = {}

    def fake_post(path, body):
        rec._captured = {"_path": path, **body}
        return {"choices": [{"message": {"content": content}}]}

    rec._post = fake_post
    return rec


def _recognize(rec, w: int, h: int, options: dict | None = None) -> str:
    return rec.recognize(Image.new("RGB", (w, h), "white"), Region.from_bbox(0, 0, w, h), options or {})


def _uploaded(body: dict) -> Image.Image:
    url = body["messages"][0]["content"][0]["image_url"]["url"]
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def test_builds_vision_request_with_the_trained_prompt():
    rec = _rec()
    assert _recognize(rec, 100, 50) == "こんにちは"  # content trimmed
    b = rec._captured
    assert b["_path"] == "/v1/chat/completions"
    assert b["temperature"] == 0 and b["max_tokens"] == 1024 and b["stream"] is False
    image_part, text_part = b["messages"][0]["content"]
    assert image_part["image_url"]["url"].startswith("data:image/png;base64,")
    assert text_part["text"] == PROMPT


def test_cap_downscales_before_upload():
    rec = _rec()
    cap = rec.OPTION_SCHEMA["max_pixels"]["default"]
    _recognize(rec, 1000, 1000)
    sent = _uploaded(rec._captured)
    assert 0.9 * cap <= sent.width * sent.height <= cap
    _recognize(rec, 100, 100)
    assert _uploaded(rec._captured).size == (100, 100)
    _recognize(rec, 1000, 1000, {"max_pixels": 0})
    assert _uploaded(rec._captured).size == (1000, 1000)


def test_empty_content_is_empty_string():
    """A crop with no readable text is normal, not an error."""
    for content in ("", None):
        assert _recognize(_rec(content), 10, 10) == ""


def test_endpoint_is_its_own():
    assert PaddleOcrVlMangaYomiframeRecognizer().endpoint == "http://127.0.0.1:8092"
    os.environ["LLAMACPP_YOMIFRAME_ENDPOINT"] = "http://example:9/"
    try:
        assert PaddleOcrVlMangaYomiframeRecognizer().endpoint == "http://example:9"
    finally:
        del os.environ["LLAMACPP_YOMIFRAME_ENDPOINT"]


TESTS = [
    test_builds_vision_request_with_the_trained_prompt,
    test_cap_downscales_before_upload,
    test_empty_content_is_empty_string,
    test_endpoint_is_its_own,
]
