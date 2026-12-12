"""routes/settings_routes.py tests — engine/language/device selection endpoints."""
from __future__ import annotations

from tests.helpers import client, run


def test_set_engines_validates():
    c = client()
    assert c.post(
        "/set_engines/",
        json={"detector": "dummy", "recognizer": "dummy", "translator": "dummy"},
    ).status_code == 200
    assert c.post("/set_engines/", json={"detector": "nope"}).status_code == 400


def test_set_languages_validates():
    c = client()
    assert c.post("/set_languages/", json={"lang_src": "ja", "lang_dst": "ko"}).status_code == 200
    assert c.post("/set_languages/", json={"lang_src": "xx", "lang_dst": "ko"}).status_code == 400


def test_set_engine_device_validates():
    """Per-engine device override: set it, remove it (empty -> engine default),
    reject a bad device and an unknown engine. A real change drops that engine's
    cached instance so it reloads on the resolved device."""
    from app.state import state

    c = client()
    try:
        r = c.post("/set_engine_device/", json={"engine": "dummy", "device": "cuda"})
        assert r.status_code == 200 and r.json()["device"] == "cuda"
        assert state.resolve_device_for("dummy") == "cuda"
        # an indexed GPU is accepted (format-only validation) and persists verbatim
        r = c.post("/set_engine_device/", json={"engine": "dummy", "device": "cuda:1"})
        assert r.status_code == 200 and r.json()["device"] == "cuda:1"
        assert state.resolve_device_for("dummy") == "cuda:1"
        # blank removes the override -> back to the engine's DEFAULT_DEVICE
        assert c.post("/set_engine_device/", json={"engine": "dummy", "device": ""}).json()["device"] == ""
        assert state.resolve_device_for("dummy") is None
        # malformed / unknown devices -> 400
        assert c.post("/set_engine_device/", json={"engine": "dummy", "device": "tpu"}).status_code == 400
        assert c.post("/set_engine_device/", json={"engine": "dummy", "device": "cuda:x"}).status_code == 400
        assert c.post("/set_engine_device/", json={"engine": "dummy", "device": "gpu"}).status_code == 400
        # unknown engine -> 400
        assert c.post("/set_engine_device/", json={"engine": "nope", "device": "cpu"}).status_code == 400
    finally:
        state.set_engine_device("dummy", None)


def test_set_recognize_concurrency_validates():
    """Per-engine recognize worker-pool size: set it, reset it (null -> global
    default), reject an unknown engine. A real change invalidates the pool under the
    gate writer (no-op here — dummy is never pooled)."""
    from app.state import state

    c = client()
    try:
        r = c.post("/set_recognize_concurrency/", json={"engine": "dummy", "concurrency": 4})
        assert r.status_code == 200 and r.json()["concurrency"] == 4
        assert state.resolve_recognize_concurrency("dummy") == 4
        # a sub-1 value is floored to 1 (still a 1-worker pool for this engine)
        r = c.post("/set_recognize_concurrency/", json={"engine": "dummy", "concurrency": 0})
        assert r.status_code == 200 and r.json()["concurrency"] == 1
        # null resets to the global default -> the override is removed
        assert c.post("/set_recognize_concurrency/", json={"engine": "dummy", "concurrency": None}).status_code == 200
        assert "dummy" not in state.selection.recognize_concurrency
        # unknown engine -> 400
        assert c.post("/set_recognize_concurrency/", json={"engine": "nope", "concurrency": 2}).status_code == 400
    finally:
        state.set_recognize_concurrency("dummy", None)


def test_set_recognize_concurrency_resizes_gate():
    """The gate width mirrors the pool size: changing the ACTIVE recognizer's worker
    count swaps in a gate of that width (in-flight inference finishes on the old
    one); a non-active engine's change leaves the gate alone."""
    from app.state import state

    c = client()
    saved = state.selection.recognizer
    try:
        assert c.post("/set_engines/", json={"recognizer": "dummy"}).status_code == 200
        old_gate = state.inference_gate
        assert c.post("/set_recognize_concurrency/", json={"engine": "dummy", "concurrency": 3}).status_code == 200
        assert state.inference_gate is not old_gate                   # active engine -> gate swapped...
        assert state.inference_gate._k == 3                           # ...at the pool's width
    finally:
        state.set_recognize_concurrency("dummy", None)
        state.set_engines(None, saved, None)
        state.rebuild_inference_gate()


TESTS = [
    test_set_engines_validates,
    test_set_languages_validates,
    test_set_engine_device_validates,
    test_set_recognize_concurrency_validates,
    test_set_recognize_concurrency_resizes_gate,
]

if __name__ == "__main__":
    import sys

    sys.exit(run(TESTS, "test_routes_settings"))
