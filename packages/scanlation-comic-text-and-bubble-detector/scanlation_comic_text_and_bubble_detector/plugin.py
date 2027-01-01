"""ComicTextAndBubbleDetector — comic/manga text detector (ONNX Runtime, CPU).

The model (ogkalu/comic-text-and-bubble-detector, its v4-s INT8 export) classifies
each region as bubble / text_bubble / text_free; for recognition we keep only the
text regions (text_bubble + text_free), drop the whole-bubble container, and dedup
the overlaps an NMS-free detector leaves behind. Where the defaults come from is in
BENCHMARKS.md section 1. The geometry lives in ``postprocess`` (model-free,
unit-tested); this file is just load + inference.

onnxruntime is imported lazily so the module imports (and the registry discovers
the class) without it. The weights are one file fetched explicitly by install() into
``<models>/comic-text-and-bubble-detector``; load() never downloads, matching the
project's explicit-install rule.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scanlation_sdk.context import context
from scanlation_sdk.contracts import Region
from scanlation_sdk.local_engine import LocalModelEngineBase, install_hint, to_rgb
from . import postprocess


class ComicTextAndBubbleDetector(LocalModelEngineBase):
    name = "comic-text-and-bubble-detector"
    display_name = "comic-text-and-bubble-detector"
    homepage = "https://huggingface.co/ogkalu/comic-text-and-bubble-detector"
    description = "ogkalu/comic-text-and-bubble-detector (v4-s, INT8 ONNX) comic/manga text & bubble detector. Runs on CPU. 11MB."
    CPU_ONLY = True  # onnxruntime's stock wheel has no GPU backend
    # OPTION_SCHEMA is the single source of these defaults; detect() reads the resolved options.
    OPTION_SCHEMA = {
        "conf": {"type": float, "default": 0.25, "description": "Confidence threshold; raise to drop weak/noise boxes."},
        "nms_iou": {"type": float, "default": 0.6, "description": "Drop a box overlapping a kept one past this IoU (1.0 = off)."},
        "contain_thresh": {"type": float, "default": 0.85, "description": "Drop a box this fraction nested inside a kept one (IoS; 1.0 = off)."},
        "min_area": {"type": int,
                     "default": int(os.environ.get("SCANLATION_DETECT_MIN_AREA", "0")),
                     "description": "Drop boxes under this area in pixels. 0 = off. Confidence cannot remove "
                                    "high-scoring specks of noise; size can."},
        "min_side": {"type": int,
                     "default": int(os.environ.get("SCANLATION_DETECT_MIN_SIDE", "0")),
                     "description": "Drop boxes whose shorter side is under this many pixels. 0 = off. Catches "
                                    "thin slivers that pass an area floor."},
    }
    SUPPORTED_SRC = ["ja", "en", "zh", "ko"]

    REPO = "ogkalu/comic-text-and-bubble-detector"
    WEIGHTS = "detector-v4-s_int8.onnx"
    INPUT_SIZE = (640, 640)  # fixed by the export; the page's aspect ratio is not kept
    LABELS = ("bubble", "text_bubble", "text_free")  # class ids, in the model card's order
    KEEP_LABELS = {"text_bubble", "text_free"}  # drop the whole-"bubble" container box
    INSTALL_HINT = install_hint(
        "comic-text-and-bubble-detector",
        extra=", or set SCANLATION_COMIC_TEXT_AND_BUBBLE_DETECTOR_MODEL=/path/to/model_dir.",
    )

    def __init__(self) -> None:
        self._session = None

    # --- weights / install ---
    def _model_dir(self) -> Path:
        env = os.environ.get("SCANLATION_COMIC_TEXT_AND_BUBBLE_DETECTOR_MODEL")
        return Path(env) if env else context.models_dir / "comic-text-and-bubble-detector"

    def is_installed(self) -> bool:
        return (self._model_dir() / self.WEIGHTS).is_file()

    def _download(self) -> None:
        """Download the v4-s INT8 weights (~11MB) into <models>/comic-text-and-bubble-detector.
        Only that file — the repo also holds earlier, much larger exports."""
        from huggingface_hub import hf_hub_download

        d = self._model_dir()
        d.mkdir(parents=True, exist_ok=True)
        self._log.info("installing %s from %s -> %s", self.WEIGHTS, self.REPO, d)
        hf_hub_download(self.REPO, self.WEIGHTS, local_dir=str(d))
        self._log.info("%s installed -> %s", self.WEIGHTS, d)

    def _load(self, device: str) -> None:
        # The stock wheel reports usage to Microsoft unless this is set before it initializes.
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
        import onnxruntime as ort  # lazy

        self._session = ort.InferenceSession(
            str(self._model_dir() / self.WEIGHTS), providers=["CPUExecutionProvider"])

    def _unload(self) -> None:
        self._session = None

    # --- inference ---
    def detect(self, image: Image.Image, options: dict[str, Any]) -> list[Region]:
        options = self.resolve_options(options)
        conf = options["conf"]
        nms_iou = options["nms_iou"]
        contain_thresh = options["contain_thresh"]

        img = to_rgb(image)
        pixels = np.asarray(img.resize(self.INPUT_SIZE, Image.BILINEAR), dtype=np.float32) / 255
        labels, boxes, scores = self._session.run(["labels", "boxes", "scores"], {
            "images": pixels.transpose(2, 0, 1)[None],
            # (width, height). Swapped, every box comes back at the wrong scale — and the
            # box count stays right, so nothing looks broken.
            "orig_target_sizes": np.array([img.size], dtype=np.int64),
        })
        dets = [
            postprocess.Det(tuple(float(v) for v in box), self.LABELS[int(lab)], float(sc))
            for lab, box, sc in zip(labels[0], boxes[0], scores[0]) if sc >= conf
        ]
        dets = postprocess.filter_labels(dets, self.KEEP_LABELS)  # drop bubble containers
        # Size floor before dedup: a high-scoring speck would otherwise suppress the
        # real box it overlaps, since dedup keeps whichever scored higher.
        dets = postprocess.filter_small(dets, options["min_area"], options["min_side"])
        dets = postprocess.dedup(dets, nms_iou, contain_thresh)   # kill NMS-free overlaps
        return postprocess.to_regions(dets)
