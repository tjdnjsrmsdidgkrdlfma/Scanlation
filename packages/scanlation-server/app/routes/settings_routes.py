"""Selection endpoints (POST): choose the per-role engines and languages, and set
the per-engine compute device and recognize-pool size (which also sets the
inference-gate width — the gate mirrors the pool).

Selection is validated (name must exist / language must be known) but engines
are NOT eagerly loaded — that happens lazily on first run_pipeline.
"""
from __future__ import annotations

import re

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from scanlation_sdk.context import LANGUAGES
from . import require_known_engine
from ..engine_pool import POOLS, recognize_pool
from ..registry import ROLE_NAMES, registry
from ..schemas import (
    SetEngineDeviceRequest,
    SetLanguagesRequest,
    SetEnginesRequest,
    SetRecognizeConcurrencyRequest,
)
from ..state import state

router = APIRouter()

# GPU ("cuda") also covers ROCm — a ROCm torch build exposes HIP under the
# torch.cuda namespace, so ".to('cuda')" works there too.
# Format-only: accept cpu / cuda / cuda:<n>. Which indices actually exist is the
# UI's job (it only offers enumerated GPUs) and pick_device's (range-check + fall
# back at load), so this route stays torch-free and testable without a GPU.
_DEVICE_RE = re.compile(r"^(cpu|cuda(:\d+)?)$")


@router.post("/set_engines/")
def set_engines(req: SetEnginesRequest) -> dict:
    for role in ROLE_NAMES:
        name = getattr(req, role)
        if name and not registry.has(role, name):
            raise HTTPException(status_code=400, detail=f"unknown {role}: {name}")
    state.set_engines(req.detector, req.recognizer, req.translator)
    return {}


@router.post("/set_languages/")
def set_languages(req: SetLanguagesRequest) -> dict:
    for code in (req.lang_src, req.lang_dst):
        if code not in LANGUAGES:
            raise HTTPException(status_code=400, detail=f"unknown language: {code}")
    state.set_languages(req.lang_src, req.lang_dst)
    return {}


def _apply_engine_device(engine: str, dev: str | None) -> None:
    """Persist the device + drop the engine's cached instance so its next request
    reloads on it. Each pool's invalidate drains its own in-flight run first, so a
    DETECT — which runs OFF the inference_gate, and so isn't excluded by the writer around
    this — can't have its engine torn out mid-forward. Runs in a threadpool (that
    drain can wait on a detect, ~270ms, and must not block the event loop)."""
    state.set_engine_device(engine, dev)
    for role in ROLE_NAMES:
        if registry.has(role, engine):
            registry.unload_one(role, engine)
    for pool in POOLS:  # rebuild on the new device (no-op for a pool not holding it)
        pool.invalidate(engine)


@router.post("/set_engine_device/")
async def set_engine_device(req: SetEngineDeviceRequest) -> dict:
    """Per-engine compute-device override (empty device removes it -> the engine's
    DEFAULT_DEVICE). On a real change, drop that engine's cached instance (under the
    gate writer for recognize; each pool drains its own in-flight run) so its next
    request reloads on the resolved device."""
    dev = req.device.strip().lower()
    if dev and not _DEVICE_RE.match(dev):
        raise HTTPException(status_code=400, detail="device must be cpu, cuda, or cuda:<n>")
    require_known_engine(req.engine)
    if (dev or None) != state.resolve_device_for(req.engine):
        async with state.inference_gate.writer():  # exclusive vs in-flight recognize while we swap
            await run_in_threadpool(_apply_engine_device, req.engine, dev or None)
    return {"status": "success", "device": state.resolve_device_for(req.engine) or ""}


@router.post("/set_recognize_concurrency/")
async def set_recognize_concurrency(req: SetRecognizeConcurrencyRequest) -> dict:
    """Per-engine recognize worker-pool size (null resets to the global default).
    On a real change, invalidate the pool under the gate writer so the next run rebuilds
    at the new size and no run is torn down mid-flight. The gate width mirrors the
    pool, so for the ACTIVE recognizer swap in a resized gate afterwards (outside
    the writer block — the block holds the OLD gate and releases into it safely;
    swapping after just keeps "drain, then replace" readable). In-flight inference
    finishes on the old gate (the same runtime-swap pattern as translate_sem)."""
    require_known_engine(req.engine)
    new = None if req.concurrency is None else max(1, int(req.concurrency))
    if new != state.selection.recognize_concurrency.get(req.engine):
        async with state.inference_gate.writer():  # exclusive vs all in-flight inference while we tear the pool down
            state.set_recognize_concurrency(req.engine, new)
            recognize_pool.invalidate(req.engine)
        if req.engine == state.selection.recognizer:
            state.rebuild_inference_gate()
    return {"status": "success", "concurrency": state.resolve_recognize_concurrency(req.engine)}
