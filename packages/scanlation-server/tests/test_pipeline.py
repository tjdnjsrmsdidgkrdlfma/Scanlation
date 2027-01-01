"""End-to-end pipeline with dummy engines -> deterministic golden output."""
from __future__ import annotations

from PIL import Image

from app.pipeline import (
    assign_reading_order,
    detect_and_recognize,
    detect_regions,
    recognize_regions,
    run_pipeline,
    translate_regions,
)
from scanlation_sdk.contracts import Region
from tests.fake_engines import DummyDetector, DummyRecognizer, DummyTranslator


def test_reading_order_is_right_to_left_top_to_bottom():
    # two boxes on the same row: right one must come first (manga R->L)
    left = Region.from_bbox(10, 10, 40, 30)
    right = Region.from_bbox(60, 12, 90, 32)
    ordered = assign_reading_order([left, right], rtl=True)
    assert ordered[0] is right and ordered[0].order == 0
    assert ordered[1] is left and ordered[1].order == 1


def test_reading_order_is_left_to_right_for_ltr_sources():
    # same row, ltr source (webtoon / western comic): the left box reads first
    left = Region.from_bbox(10, 10, 40, 30)
    right = Region.from_bbox(60, 12, 90, 32)
    ordered = assign_reading_order([left, right], rtl=False)
    assert ordered[0] is left and ordered[0].order == 0
    assert ordered[1] is right and ordered[1].order == 1


def test_reading_order_rows_win_over_direction():
    # a box on a later row comes after every box of the row above, either direction
    top_left = Region.from_bbox(10, 10, 40, 30)
    bottom_right = Region.from_bbox(60, 100, 90, 120)
    for rtl in (True, False):
        ordered = assign_reading_order([bottom_right, top_left], rtl=rtl)
        assert ordered[0] is top_left and ordered[1] is bottom_right


def test_lang_rtl_table_marks_only_japanese():
    """Only Japanese manga lays out right-to-left; an unknown language degrades to LTR."""
    from scanlation_sdk.context import LANGUAGES, LANG_RTL

    assert "ja" in LANG_RTL
    assert LANG_RTL.isdisjoint({"ko", "en", "zh"})
    assert LANG_RTL <= set(LANGUAGES)  # no direction for a language the popup can't pick
    assert "xx" not in LANG_RTL


def _x_centers(result):
    return [(item["bounds"][0] + item["bounds"][2]) / 2 for item in result]


def test_source_language_drives_the_order_the_translator_sees():
    """The dummy detector emits one right box and one left box on the same row. A ja
    page must hand the translator the right one first; an en page the left one."""
    img = Image.new("RGB", (400, 300), (255, 255, 255))

    def run(src):
        return run_pipeline(
            img,
            detector=DummyDetector(), recognizer=DummyRecognizer(), translator=DummyTranslator(),
            src=src, dst="ko", opt_detect={}, opt_recognize={}, opt_translate={},
        )

    ja, en = _x_centers(run("ja")), _x_centers(run("en"))
    assert ja[0] > ja[1]        # right-to-left
    assert en[0] < en[1]        # left-to-right
    assert sorted(ja) == sorted(en)  # same regions, only the order flipped


def test_dummy_pipeline_golden():
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    result = run_pipeline(
        img,
        detector=DummyDetector(),
        recognizer=DummyRecognizer(),
        translator=DummyTranslator(),
        src="ja", dst="ko",
        opt_detect={}, opt_recognize={}, opt_translate={},
    )
    assert len(result) == 2
    assert result[0]["source"] == "REGION-0"
    assert result[0]["destination"] == "[ja->ko] REGION-0"
    assert result[1]["source"] == "REGION-1"
    for item in result:
        assert len(item["bounds"]) == 4
        x0, y0, x1, y1 = item["bounds"]
        assert 0 <= x0 < x1 <= 400 and 0 <= y0 < y1 <= 300


class _BatchRecorder:
    """Translator exposing translate_batch — records which path the pipeline took
    and returns results aligned to input order (so we can assert ordering)."""
    name = "batchfake"

    def __init__(self):
        self.batch_calls = 0
        self.single_calls = 0

    def translate(self, text, src, dst, options):
        self.single_calls += 1
        return f"[one->{dst}] {text}"

    def translate_batch(self, texts, src, dst, options):
        self.batch_calls += 1
        return [f"[batch->{dst}] {t}" for t in texts]


def test_batch_path_used_when_available_and_order_preserved():
    # A translator with translate_batch must be driven via ONE batch call (not the
    # per-text loop), and the result order must still match reading order.
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    tr = _BatchRecorder()
    result = run_pipeline(
        img,
        detector=DummyDetector(), recognizer=DummyRecognizer(), translator=tr,
        src="ja", dst="ko", opt_detect={}, opt_recognize={}, opt_translate={},
    )
    assert len(result) == 2
    assert tr.batch_calls == 1 and tr.single_calls == 0  # one batch, no per-text
    assert result[0]["source"] == "REGION-0" and result[0]["destination"] == "[batch->ko] REGION-0"
    assert result[1]["source"] == "REGION-1" and result[1]["destination"] == "[batch->ko] REGION-1"


def test_no_batch_method_falls_back_to_per_text():
    # DummyTranslator has no translate_batch -> pipeline uses the per-text loop.
    assert not hasattr(DummyTranslator(), "translate_batch")
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    result = run_pipeline(
        img,
        detector=DummyDetector(), recognizer=DummyRecognizer(), translator=DummyTranslator(),
        src="ja", dst="ko", opt_detect={}, opt_recognize={}, opt_translate={},
    )
    assert result[0]["destination"] == "[ja->ko] REGION-0"  # dummy per-text echo


def test_page_translator_is_given_the_page():
    # translate_page wins over translate_batch and receives the image the run was given.
    class PageReader(_BatchRecorder):
        def translate_page(self, texts, page, src, dst, options):
            self.page = page
            return [f"[page->{dst}] {t}" for t in texts]

    img = Image.new("RGB", (400, 300), (255, 255, 255))
    tr = PageReader()
    result = run_pipeline(
        img,
        detector=DummyDetector(), recognizer=DummyRecognizer(), translator=tr,
        src="ja", dst="ko", opt_detect={}, opt_recognize={}, opt_translate={},
    )
    assert tr.page is img and tr.batch_calls == 0 and tr.single_calls == 0
    assert [item["destination"] for item in result] == ["[page->ko] REGION-0", "[page->ko] REGION-1"]


def test_translator_gets_one_line_per_text_and_source_keeps_its_breaks():
    # Both translator paths see the joined text; the wire source stays as recognized.
    region = Region.from_bbox(10, 10, 40, 30)
    for translator, tag in ((_BatchRecorder(), "batch->ko"), (DummyTranslator(), "ja->ko")):
        result = translate_regions(
            [("歩いて\nいる", region), ("a \n\n b", region), ("一行", region)],
            page=Image.new("RGB", (100, 50)), translator=translator, src="ja", dst="ko", opt_translate={},
        )
        assert [item["destination"] for item in result] == [
            f"[{tag}] 歩いて いる", f"[{tag}] a b", f"[{tag}] 一行"]
        assert [item["source"] for item in result] == ["歩いて\nいる", "a \n\n b", "一行"]


class _FakePool:
    """Stand-in for the recognize EnginePool: records that the pool path ran and echoes
    POOL-<i> per crop in input order (so we can assert order is preserved without
    spawning real worker processes — the real multiprocess run is bench-validated).
    ``boom`` makes run() raise BrokenProcessPool to exercise the propagate path."""
    def __init__(self, boom=False):
        self.calls = 0
        self.boom = boom

    def run(self, items):  # items = [(crop, options), ...]
        self.calls += 1
        if self.boom:
            from concurrent.futures.process import BrokenProcessPool
            raise BrokenProcessPool("boom")
        return [(f"POOL-{i}", 1.0) for i in range(len(items))]  # (text, elapsed_ms)


def test_recognize_pool_path_used_and_order_preserved():
    # With a pool, detect_and_recognize fans crops out via pool.run (not the per-crop
    # loop) and zips the results back onto regions in reading order. recognizer is None.
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    pool = _FakePool()
    recognized, timing = detect_and_recognize(
        img, detector=DummyDetector(), recognizer=None, src="ja",
        opt_detect={}, opt_recognize={}, pool=pool, rec_name="fake",
    )
    assert pool.calls == 1
    assert [t for t, _ in recognized] == ["POOL-0", "POOL-1"]   # order preserved
    assert [r.order for _, r in recognized] == [0, 1]           # reading order intact
    assert "recognize_ms" in timing
    assert timing["raw_regions"] == 2                           # both detected regions
    assert len(timing["region_details"]) == 2                   # one stat row per crop
    assert timing["region_details"][0]["recognize_ms"] == 1.0   # per-crop ms from _FakePool


def test_no_pool_uses_per_crop_loop():
    # Without a pool, the in-process per-crop loop runs on the recognizer directly.
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    recognized, _timing = detect_and_recognize(
        img, detector=DummyDetector(), recognizer=DummyRecognizer(), src="ja",
        opt_detect={}, opt_recognize={},
    )
    assert [t for t, _ in recognized] == ["REGION-0", "REGION-1"]


def test_recognize_pool_broken_propagates():
    # A pool that stays broken (after its own internal rebuild+retry) propagates:
    # the request fails rather than the pipeline silently loading the model in-process
    # (which would double the VRAM the pool exists to isolate). See EnginePool.run.
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    raised = False
    try:
        detect_and_recognize(
            img, detector=DummyDetector(), recognizer=None, src="ja",
            opt_detect={}, opt_recognize={}, pool=_FakePool(boom=True), rec_name="fake",
        )
    except Exception as exc:  # noqa: BLE001
        raised = type(exc).__name__ == "BrokenProcessPool"
    assert raised


# --- the split stages (detect off-gate, recognize under it) the orchestrator drives ---
def test_detect_regions_orders_in_place_and_times():
    # detect_regions is the only caller of assign_reading_order; it sets region.order
    # in place so a later recognize_regions sees the same ordered Regions.
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    regions, detect_ms = detect_regions(img, detector=DummyDetector(), src="ja", opt_detect={})
    assert [r.order for r in regions] == [0, 1]          # ja page: right-to-left order assigned
    assert isinstance(detect_ms, float) and detect_ms >= 0


def test_detect_regions_pool_path_orders_worker_output():
    # With a pool the forward happens in a worker (detector is None here) and the pool
    # gets the whole page as ONE item; reading order is still assigned by the caller,
    # since the worker returns raw regions.
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    raw = DummyDetector().detect(img, {})
    seen = []

    class _DetPool:
        def run(self, items):
            seen.append(items)
            return [raw]

    regions, detect_ms = detect_regions(img, detector=None, src="ja",
                                        opt_detect={"num_boxes": 2}, pool=_DetPool(), det_name="fake")
    assert seen == [[(img, {"num_boxes": 2})]]           # one (image, options) item per page
    assert [r.order for r in regions] == [0, 1]          # order assigned here, not in the worker
    assert isinstance(detect_ms, float) and detect_ms >= 0


def test_recognize_regions_pool_path_and_order_preserved():
    # recognize_regions fans the already-detected regions out via pool.run and zips
    # results back in reading order; timing carries the per-crop stat rows.
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    regions, _ = detect_regions(img, detector=DummyDetector(), src="ja", opt_detect={})
    pool = _FakePool()
    out, timing = recognize_regions(img, regions, recognizer=None, opt_recognize={},
                                    pool=pool, rec_name="fake")
    assert pool.calls == 1
    assert [t for t, _ in out] == ["POOL-0", "POOL-1"]   # order preserved
    assert [r.order for _, r in out] == [0, 1]
    assert timing["raw_regions"] == 2 and len(timing["region_details"]) == 2
    assert timing["region_details"][0]["recognize_ms"] == 1.0
    assert "recognize_ms" in timing and "detect_ms" not in timing   # detect timed separately now


def test_recognize_regions_inprocess_path():
    # Without a pool, recognize_regions runs the in-process per-crop loop on the recognizer.
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    regions, _ = detect_regions(img, detector=DummyDetector(), src="ja", opt_detect={})
    out, _timing = recognize_regions(img, regions, recognizer=DummyRecognizer(), opt_recognize={})
    assert [t for t, _ in out] == ["REGION-0", "REGION-1"]


def test_recognize_regions_broken_pool_propagates():
    # Same propagate contract as the composed path, now on the split recognize stage.
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    regions, _ = detect_regions(img, detector=DummyDetector(), src="ja", opt_detect={})
    raised = False
    try:
        recognize_regions(img, regions, recognizer=None, opt_recognize={},
                          pool=_FakePool(boom=True), rec_name="fake")
    except Exception as exc:  # noqa: BLE001
        raised = type(exc).__name__ == "BrokenProcessPool"
    assert raised


TESTS = [
    test_reading_order_is_right_to_left_top_to_bottom,
    test_reading_order_is_left_to_right_for_ltr_sources,
    test_reading_order_rows_win_over_direction,
    test_lang_rtl_table_marks_only_japanese,
    test_source_language_drives_the_order_the_translator_sees,
    test_dummy_pipeline_golden,
    test_batch_path_used_when_available_and_order_preserved,
    test_no_batch_method_falls_back_to_per_text,
    test_page_translator_is_given_the_page,
    test_translator_gets_one_line_per_text_and_source_keeps_its_breaks,
    test_recognize_pool_path_used_and_order_preserved,
    test_no_pool_uses_per_crop_loop,
    test_recognize_pool_broken_propagates,
    test_detect_regions_orders_in_place_and_times,
    test_detect_regions_pool_path_orders_worker_output,
    test_recognize_regions_pool_path_and_order_preserved,
    test_recognize_regions_inprocess_path,
    test_recognize_regions_broken_pool_propagates,
]

if __name__ == "__main__":
    import sys

    from tests.helpers import run

    sys.exit(run(TESTS, "test_pipeline"))
