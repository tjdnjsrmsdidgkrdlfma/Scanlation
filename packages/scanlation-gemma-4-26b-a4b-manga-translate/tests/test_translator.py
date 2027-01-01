"""Request shape with and without the page image, batch and fallback — HTTP mocked."""
from __future__ import annotations

import base64
import io
import json

from PIL import Image

from scanlation_gemma_4_26b_a4b_manga_translate.plugin import Gemma4MangaTranslator
from scanlation_sdk.contracts import PageEncoder, PagePreparer, PageTranslator


def _tr(reply=lambda body: "x"):
    """A translator whose _post is faked; tr._bodies collects the request bodies."""
    tr = Gemma4MangaTranslator()
    tr._bodies = []

    def fake_post(path, body):
        # encoding ahead goes to the token counter, everything else to the completion route
        assert path == "/v1/chat/completions" + ("/input_tokens" if "encode_media" in body else "")
        tr._bodies.append(body)
        return {"choices": [{"message": {"content": reply(body)}}]}

    tr._post = fake_post
    return tr


def _user(body: dict):
    return body["messages"][1]["content"]


def _sent(body: dict) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(_user(body)[0]["image_url"]["url"].split(",", 1)[1])))


def _page(w: int, h: int) -> Image.Image:
    return Image.new("RGB", (w, h), "white")


def test_page_goes_in_before_the_texts():
    tr = _tr(lambda body: json.dumps({"t0": " 가 ", "t1": "나"}))
    assert isinstance(tr, PageTranslator)
    out = tr.translate_page(["一", " ", "二"], _page(300, 400), "ja", "ko", {})
    assert out == ["가", "", "나"]  # blank kept in place, not sent
    (b,) = tr._bodies
    image_part, text_part = _user(b)
    assert image_part["type"] == "image_url" and _sent(b).size == (300, 400)
    assert '0: "一"\n1: "二"' in text_part["text"] and 'dst="korean"' in text_part["text"]
    assert b["response_format"]["json_schema"]["schema"]["required"] == ["t0", "t1"]
    assert b["chat_template_kwargs"] == {"enable_thinking": False}
    assert b["model"] == "gemma-4-26b-a4b-manga-translate" and b["dry_multiplier"] == 0.8


def test_page_is_scaled_to_the_longer_side():
    for size, options, want in (
        ((1500, 3000), {}, (600, 1200)),
        ((3000, 1500), {"page_max_side": 600}, (600, 300)),
        ((3000, 1500), {"page_max_side": 0}, (3000, 1500)),
        ((10, 20000), {}, (1, 1200)),
    ):
        tr = _tr(lambda body: json.dumps({"t0": "x"}))
        tr.translate_page(["一"], _page(*size), "ja", "ko", options)
        assert _sent(tr._bodies[0]).size == want


def test_fallback_keeps_the_page():
    tr = _tr(lambda body: "not json" if "response_format" in body else "fb")
    assert tr.translate_page(["一", "二"], _page(30, 40), "ja", "ko", {}) == ["fb", "fb"]
    assert len(tr._bodies) == 3 and all(_sent(b).size == (30, 40) for b in tr._bodies)


def test_without_a_page_it_is_text_only():
    tr = _tr()
    assert tr.translate("一", "ja", "ko", {}) == "x"
    assert isinstance(_user(tr._bodies[0]), str)


def test_all_blank_makes_no_call():
    tr = _tr()
    assert tr.translate_page(["", " "], _page(30, 40), "ja", "ko", {}) == ["", ""]
    assert tr._bodies == []


def test_prepare_reads_what_the_translation_opens_with():
    # Anything that differs before the texts would make the server read the image again.
    tr = _tr(lambda body: json.dumps({"t0": "x"}))
    assert isinstance(tr, PagePreparer)
    options = {"system_prompt": "SYS", "context": "ctx", "page_max_side": 200}
    assert tr.prepare_page(_page(300, 400), "ja", "ko", options) is None
    tr.translate_page(["一"], _page(300, 400), "ja", "ko", options)
    ahead, real = tr._bodies
    assert ahead["messages"][0] == real["messages"][0] and _user(ahead)[0] == _user(real)[0]
    head, text = _user(ahead)[1]["text"], _user(real)[1]["text"]
    assert 'context="ctx"' in head and text.startswith(head) and len(text) > len(head)
    assert ahead["max_tokens"] == 0 and ahead["add_generation_prompt"] is False
    assert "max_tokens" not in real and "add_generation_prompt" not in real


def test_encode_sends_the_page_the_translation_will_send():
    # The server recognizes the image by its pixels: another size would be encoded again.
    tr = _tr(lambda body: json.dumps({"t0": "x"}))
    assert isinstance(tr, PageEncoder)
    assert tr.encode_page(_page(300, 400), {"page_max_side": 200}) is None
    tr.translate_page(["一"], _page(300, 400), "ja", "ko", {"page_max_side": 200})
    ahead, real = tr._bodies
    assert ahead["encode_media"] is True and "encode_media" not in real
    assert _user(ahead)[0] == _user(real)[0]


TESTS = [
    test_page_goes_in_before_the_texts,
    test_page_is_scaled_to_the_longer_side,
    test_fallback_keeps_the_page,
    test_without_a_page_it_is_text_only,
    test_all_blank_makes_no_call,
    test_prepare_reads_what_the_translation_opens_with,
    test_encode_sends_the_page_the_translation_will_send,
]
