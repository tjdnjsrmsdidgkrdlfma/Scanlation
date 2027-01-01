"""Contract/Region invariants + plugin protocol conformance + the SDK's
device policy and local-model lifecycle base."""
from __future__ import annotations

import sys
import types

import numpy as np

from scanlation_sdk.contracts import BatchTranslator, Detector, Recognizer, Region, Translator
from scanlation_sdk.device import device_label, pick_device, release_cuda_cache
from scanlation_sdk.local_engine import LocalModelEngineBase
from tests.fake_engines import DummyDetector, DummyRecognizer, DummyTranslator


def test_region_from_bbox_shape_and_wire():
    r = Region.from_bbox(10, 20, 110, 70)
    assert r.polygon.shape == (4, 2)
    assert r.bbox == (10, 20, 110, 70)
    assert r.wire_box() == [10, 20, 110, 70]  # == client [l, b, r, t]
    assert r.angle == 0.0


def test_region_from_quad_bbox_is_enclosing():
    quad = [[10, 0], [30, 10], [20, 30], [0, 20]]  # diamond
    r = Region.from_quad(quad, angle=15.0)
    assert r.bbox == (0, 0, 30, 30)
    assert r.angle == 15.0


def test_region_label_defaults_empty_and_passes_through():
    assert Region.from_bbox(0, 0, 10, 10).label == ""          # unclassified default
    r = Region.from_bbox(0, 0, 10, 10, label="text_free")
    assert r.label == "text_free"                              # detector class carried
    assert len(r.wire_box()) == 4                              # label stays off the wire


def test_dummy_engines_satisfy_protocols():
    assert isinstance(DummyDetector(), Detector)
    assert isinstance(DummyRecognizer(), Recognizer)
    assert isinstance(DummyTranslator(), Translator)


def test_batch_translator_narrows_translator():
    """BatchTranslator is the optional capability pipeline._translate_all tests for:
    a plain translator satisfies Translator but not BatchTranslator."""
    class _Batchy:
        def translate(self, text, src, dst, options): return text
        def translate_batch(self, texts, src, dst, options): return list(texts)

    assert not isinstance(DummyTranslator(), BatchTranslator)
    assert isinstance(_Batchy(), Translator) and isinstance(_Batchy(), BatchTranslator)


def test_dummy_detector_emits_rotated_region():
    img_like = type("I", (), {"size": (400, 300)})()
    regions = DummyDetector().detect(img_like, {})
    assert len(regions) == 2
    angles = [r.angle for r in regions]
    assert any(abs(a) > 1.0 for a in angles)  # at least one rotated quad
    for r in regions:
        assert isinstance(r.polygon, np.ndarray) and r.polygon.shape == (4, 2)


# --- SDK device policy (shared by every local-model engine) ----------------
def test_pick_device_cpu_is_pinned():
    """hint 'cpu' -> always CPU, regardless of GPU presence (case-insensitive)."""
    assert pick_device("cpu") == "cpu"
    assert pick_device("CPU") == "cpu"


def test_pick_device_gpu_uses_cuda_when_available():
    """hint != 'cpu' -> cuda if torch reports it, else a safe CPU fallback.
    Computed against the same torch check so it's deterministic on any host."""
    expected = "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            expected = "cuda"
    except Exception:  # noqa: BLE001 - no torch -> stays cpu
        pass
    assert pick_device("cuda") == expected


def _fake_torch(available, count):
    """Minimal torch stub exposing only the cuda bits pick_device reads."""
    m = types.ModuleType("torch")
    m.cuda = types.SimpleNamespace(is_available=lambda: available, device_count=lambda: count)
    return m


def test_pick_device_index_preserved_and_ranged():
    """hint 'cuda:N' -> 'cuda:N' when N is a real device; out-of-range/unparseable
    -> bare 'cuda'; no GPU -> cpu. Torch is stubbed so this is deterministic."""
    orig = sys.modules.get("torch")
    try:
        sys.modules["torch"] = _fake_torch(True, 2)
        assert pick_device("cuda:0") == "cuda:0"
        assert pick_device("cuda:1") == "cuda:1"
        assert pick_device("cuda:5") == "cuda"     # out of range -> default GPU
        assert pick_device("cuda:x") == "cuda"     # unparseable index -> default GPU
        assert pick_device("cuda") == "cuda"
        assert pick_device("cpu") == "cpu"
        sys.modules["torch"] = _fake_torch(False, 0)
        assert pick_device("cuda:1") == "cpu"      # no GPU -> cpu fallback
    finally:
        if orig is not None:
            sys.modules["torch"] = orig
        else:
            sys.modules.pop("torch", None)


def test_release_cuda_cache_never_initializes():
    """release_cuda_cache empties the cache only when a HIP/CUDA context already
    exists (is_initialized). It must NOT consult is_available() (which initializes
    the runtime) on an uninitialized process: that context would open every GPU's
    node for the process lifetime and pin the cards at D0, blocking idle
    runtime-suspend after a CPU-only engine's unload."""
    orig = sys.modules.get("torch")
    try:
        calls: list[str] = []

        def _stub(initialized):
            m = types.ModuleType("torch")
            m.cuda = types.SimpleNamespace(
                is_initialized=lambda: initialized,
                # both are tripwires: calling either on the uninitialized path is the bug
                is_available=lambda: calls.append("is_available") or True,
                empty_cache=lambda: calls.append("empty_cache"),
            )
            return m

        sys.modules["torch"] = _stub(False)
        release_cuda_cache()
        assert calls == []                       # no context -> nothing touched, no init probe
        sys.modules["torch"] = _stub(True)
        release_cuda_cache()
        assert calls == ["empty_cache"]          # context exists -> cache actually freed
    finally:
        if orig is not None:
            sys.modules["torch"] = orig
        else:
            sys.modules.pop("torch", None)


def test_device_label_index():
    """device_label maps cpu/cuda and formats an indexed GPU."""
    assert device_label("cpu") == "CPU"
    assert device_label("cuda") == "GPU"
    assert device_label("cuda:0") == "GPU 0"
    assert device_label("cuda:1") == "GPU 1"


# --- LocalModelEngineBase lifecycle -----------------------------------------
def test_local_engine_lifecycle():
    """The base enforces install/load guards and the never-download-in-load rule."""

    class Fake(LocalModelEngineBase):
        name = "fake"
        INSTALL_HINT = "Run the fake installer."

        def __init__(self):
            self.installed = False
            self.downloads = 0
            self.loads = 0
            self.model = None

        def is_installed(self):
            return self.installed

        def _download(self):
            self.downloads += 1
            self.installed = True

        def _load(self, device):
            self.loads += 1
            self.model = device  # any truthy resource

        def _unload(self):
            self.model = None

    e = Fake()
    # load before install -> refuses with the hint (never downloads implicitly)
    try:
        e.load()
        raise AssertionError("load() must raise when not installed")
    except RuntimeError as exc:
        assert "fake weights not installed" in str(exc)
        assert "Run the fake installer." in str(exc)
    assert e.downloads == 0

    e.install()
    assert e.downloads == 1
    e.install()  # idempotent: already installed -> no re-download
    assert e.downloads == 1

    e.load()
    e.load()  # loaded guard: second call is a no-op
    assert e.loads == 1 and e.model is not None

    e.unload()
    assert e.model is None
    e.load()  # reload after unload works
    assert e.loads == 2


def test_local_engine_device_override():
    """No override -> load() resolves DEFAULT_DEVICE; _device_override wins when set.
    pick_device is stubbed to identity so the hint reaching _load is observable
    (a real GPU-less host would otherwise fold cuda -> cpu)."""
    import scanlation_sdk.local_engine as le

    class Fake(LocalModelEngineBase):
        name = "fake"
        DEFAULT_DEVICE = "cuda"

        def is_installed(self):
            return True

        def _download(self):
            pass

        def _load(self, device):
            self.dev = device

        def _unload(self):
            self.dev = None

    orig = le.pick_device
    le.pick_device = lambda hint: hint  # identity: observe the hint, not the GPU probe
    try:
        e = Fake()
        e.load()
        assert e.dev == "cuda"      # DEFAULT_DEVICE when no override
        e.unload()
        e._device_override = "cpu"
        e.load()
        assert e.dev == "cpu"       # per-engine override wins
        e.unload()
        e.CPU_ONLY, e._device_override = True, "cuda"
        e.load()
        assert e.dev == "cpu"       # nothing to override
    finally:
        le.pick_device = orig


TESTS = [
    test_region_from_bbox_shape_and_wire,
    test_region_from_quad_bbox_is_enclosing,
    test_region_label_defaults_empty_and_passes_through,
    test_dummy_engines_satisfy_protocols,
    test_batch_translator_narrows_translator,
    test_dummy_detector_emits_rotated_region,
    test_pick_device_cpu_is_pinned,
    test_pick_device_gpu_uses_cuda_when_available,
    test_pick_device_index_preserved_and_ranged,
    test_release_cuda_cache_never_initializes,
    test_device_label_index,
    test_local_engine_lifecycle,
    test_local_engine_device_override,
]

if __name__ == "__main__":
    import sys

    from tests.helpers import run

    sys.exit(run(TESTS, "test_contracts"))
