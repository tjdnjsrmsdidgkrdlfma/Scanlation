"""Orchestrator internals not covered by the route tests: in-flight dedup and
the HTTP-free bad-image error. (The full pipeline path is covered end-to-end by
test_routes_run via the dummy engines.)"""
from __future__ import annotations

import asyncio
import gc
import threading
import time

from tests.fake_engines import DummyTranslator
from tests.helpers import client, payload, run


def _asyncio_complaints(coro_factory):
    """Run ``coro_factory()`` on a fresh loop and return whatever asyncio handed its
    exception handler — including the ``__del__``-time complaint a Future whose
    exception nobody read produces. The gc.collect() is what triggers that finalizer."""
    seen: list[str] = []

    async def main():
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, ctx: seen.append(ctx.get("message", ""))
        )
        await coro_factory()
        gc.collect()
        await asyncio.sleep(0)  # let any scheduled handler run

    asyncio.run(main())
    return seen


def test_run_deduped_shares_one_computation():
    """Two concurrent calls for one key run compute once and share the result."""
    from app.orchestrator import _run_deduped

    calls = {"n": 0}

    async def compute():
        calls["n"] += 1
        await asyncio.sleep(0)  # yield so the second call finds the in-flight future
        return "R"

    async def main():
        return await asyncio.gather(
            _run_deduped(("dedup-key",), compute),
            _run_deduped(("dedup-key",), compute),
        )

    results = asyncio.run(main())
    assert results == ["R", "R"]
    assert calls["n"] == 1


def test_run_deduped_shares_one_failure_with_its_waiters():
    """A failing compute runs once; the first caller and every waiter see the SAME
    exception object, and the in-flight entry is released either way."""
    from app.orchestrator import _run_deduped
    from app.state import state

    calls = {"n": 0}
    boom = RuntimeError("engine exploded")

    async def compute():
        calls["n"] += 1
        await asyncio.sleep(0)  # yield so the second call finds the in-flight future
        raise boom

    async def main():
        return await asyncio.gather(
            _run_deduped(("fail-key",), compute),
            _run_deduped(("fail-key",), compute),
            return_exceptions=True,
        )

    got = asyncio.run(main())
    assert calls["n"] == 1                       # the failure was computed once
    assert got[0] is boom and got[1] is boom     # ...and shared, not re-raised anew
    assert ("fail-key",) not in state.inflight   # released for the next request


def test_run_deduped_solo_failure_leaves_no_unretrieved_future():
    """A failure with NO waiter must not leave an exception nobody read on the
    in-flight future: asyncio complains 'Future exception was never retrieved' when
    such a future is finalized, spraying a traceback into the log on every failed run."""
    from app.orchestrator import _run_deduped

    async def compute():
        await asyncio.sleep(0)
        raise RuntimeError("engine exploded")

    async def once():
        try:
            await _run_deduped(("solo-key",), compute)
        except RuntimeError:
            pass  # the caller handles it -- that IS the retrieval

    assert _asyncio_complaints(once) == []


def test_decode_image_raises_bad_image():
    """A non-image payload raises BadImageError, not an HTTPException (the route
    owns the 400 mapping)."""
    from app.orchestrator import BadImageError, _decode_image

    try:
        _decode_image("notanimage")  # valid base64 chars, not an image
        raise AssertionError("expected BadImageError")
    except BadImageError:
        pass


class _Preparer(DummyTranslator):
    """Logs when the head start and the translation begin and end."""
    fail = False

    def __init__(self, log, read_s=0.0):
        super().__init__()
        self.log, self.read_s = log, read_s

    def prepare_page(self, page, src, dst, options):
        self.log.append("read")
        time.sleep(self.read_s)
        if self.fail:
            raise RuntimeError("server is gone")
        self.log.append("read done")

    def translate_page(self, texts, page, src, dst, options):
        self.log.append("translate")
        return [f"[{dst}] {t}" for t in texts]


def _run_pages(translator, colors, *, log, permits=1, busy=False, recognize=None, **kw):
    """run_page over blank pages at once with ``translator``, on a fresh ``permits``-wide
    translate_sem (``busy``: one permit already taken). Returns (results, free permits)."""
    import app.orchestrator as orch
    from app.registry import registry
    from app.state import state

    client()  # installs the fakes
    saved = (orch._recognize_sync, state.translate_sem, registry.get)

    def recognizing(img, regions, plan):
        log.append("recognize")
        out = (recognize or saved[0])(img, regions, plan)
        log.append("recognize done")
        return out

    async def main():
        state.translate_sem = sem = asyncio.Semaphore(permits)
        if busy:
            await sem.acquire()
            asyncio.get_running_loop().call_later(0.1, sem.release)
        pages = [payload(color=c) for c in colors]
        out = await asyncio.gather(
            *(orch.run_page(orch.make_plan(None), p["md5"], p["b64"], **kw) for p in pages),
            return_exceptions=True)
        return out, sem._value

    orch._recognize_sync = recognizing
    registry.get = lambda role, name: translator if role == "translator" else saved[2](role, name)
    try:
        return asyncio.run(main())
    finally:
        orch._recognize_sync, state.translate_sem, registry.get = saved


def test_page_is_read_while_it_is_recognized():
    """The head start runs alongside the recognizer, and the translation waits for the
    end of it even when the recognizer is done first."""
    log = []
    both = threading.Barrier(2, timeout=5)  # passes only if the two overlap

    class Reader(_Preparer):
        def prepare_page(self, *a):
            both.wait()
            super().prepare_page(*a)

    def recognize(img, regions, plan):
        both.wait()
        return [("一", regions[0])], {"recognize_ms": 1.0}

    (got,), free = _run_pages(Reader(log, read_s=0.1), [(1, 2, 3)], log=log, recognize=recognize)
    assert got[0][0]["destination"] == "[ko] 一" and free == 1
    assert log.index("recognize done") < log.index("read done") < log.index("translate")


def test_no_head_start_when_the_translator_is_busy():
    """It takes a free permit, it doesn't queue for one — and the page still translates."""
    log = []
    (got,), free = _run_pages(_Preparer(log), [(1, 2, 4)], log=log, busy=True)
    assert got[0][0]["destination"] == "[ko] REGION-0" and free == 1
    assert log == ["recognize", "recognize done", "translate"]


class _Encoder(_Preparer):
    def encode_page(self, page, options):
        self.log.append("encode")
        time.sleep(self.read_s)
        if self.fail:
            raise RuntimeError("server is gone")
        self.log.append("encode done")


def test_page_is_encoded_while_it_waits_for_its_turn():
    """Only then: a page that takes a free permit is read whole instead, and a page with
    nothing to translate is not encoded at all."""
    log = []
    (got,), free = _run_pages(_Encoder(log, read_s=0.2), [(1, 4, 1)], log=log, busy=True)
    assert got[0][0]["destination"] == "[ko] REGION-0" and free == 1
    assert log == ["recognize", "recognize done", "encode", "encode done", "translate"]

    log = []
    _run_pages(_Encoder(log), [(1, 4, 2)], log=log)
    assert "encode" not in log and "read" in log

    log = []
    (got,), free = _run_pages(_Encoder(log), [(1, 4, 3)], log=log, busy=True,
                              recognize=lambda img, regions, plan: ([], {"recognize_ms": 1.0}))
    assert got[0] == [] and free == 1 and "encode" not in log


def test_failed_encode_does_not_fail_the_page():
    log = []
    tr = _Encoder(log)
    tr.fail = True
    (got,), free = _run_pages(tr, [(1, 4, 4)], log=log, busy=True)
    assert got[0][0]["destination"] == "[ko] REGION-0" and free == 1 and "encode" in log


def test_failed_head_start_does_not_fail_the_page():
    log = []
    tr = _Preparer(log)
    tr.fail = True
    (got,), free = _run_pages(tr, [(1, 2, 5)], log=log)
    assert got[0][0]["destination"] == "[ko] REGION-0" and free == 1


def test_head_start_gives_its_permit_back():
    """However the page ends: recognizer error, nothing recognized, or several pages at
    once of which only the first finds a free permit."""
    def boom(img, regions, plan):
        raise RuntimeError("recognizer died")

    log = []
    (got,), free = _run_pages(_Preparer(log), [(1, 2, 6)], log=log, recognize=boom)
    assert isinstance(got, RuntimeError) and free == 1

    log = []
    (got,), free = _run_pages(_Preparer(log), [(1, 2, 7)], log=log,
                              recognize=lambda img, regions, plan: ([], {"recognize_ms": 1.0}))
    assert got[0] == [] and free == 1 and "translate" not in log

    log = []
    got, free = _run_pages(_Preparer(log, read_s=0.05), [(1, 3, n) for n in range(3)], log=log)
    assert all(len(r[0]) == 2 for r in got) and free == 1
    assert log.count("read") == 1 and log.count("translate") == 3


def test_recognize_only_run_does_not_read_the_page():
    log = []
    (got,), free = _run_pages(_Preparer(log), [(1, 2, 8)], log=log, skip_translate=True)
    assert got[0][0]["destination"] == "" and free == 1
    assert log == ["recognize", "recognize done"]


TESTS = [
    test_run_deduped_shares_one_computation,
    test_run_deduped_shares_one_failure_with_its_waiters,
    test_run_deduped_solo_failure_leaves_no_unretrieved_future,
    test_decode_image_raises_bad_image,
    test_page_is_read_while_it_is_recognized,
    test_no_head_start_when_the_translator_is_busy,
    test_page_is_encoded_while_it_waits_for_its_turn,
    test_failed_encode_does_not_fail_the_page,
    test_failed_head_start_does_not_fail_the_page,
    test_head_start_gives_its_permit_back,
    test_recognize_only_run_does_not_read_the_page,
]

if __name__ == "__main__":
    import sys

    sys.exit(run(TESTS, "test_orchestrator"))
