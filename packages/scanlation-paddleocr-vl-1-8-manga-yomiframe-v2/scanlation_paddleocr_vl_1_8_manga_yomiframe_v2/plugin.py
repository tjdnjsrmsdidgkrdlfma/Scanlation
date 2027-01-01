"""PaddleOCR-VL-1.8 manga v2 (YomiFrame build) — text recognition via llama-server.

A PaddleOCR-VL-1.8 fine-tune for manga: hand lettering, drawn sound words, bubbles
with two blocks of text. It ships as GGUF only, so it runs in a ``llama-server`` of
its own (model + mmproj) and this engine sends it one crop at a time over
``/v1/chat/completions``. How it reads against the other recognizers is in
BENCHMARKS.md §2; the units that serve it are under ``deploy/``.

``/admin`` exposes only what changes how the CROP is read. The prompt is the sentence
the model was trained with, so it is part of this engine rather than a setting; the
serving limits (timeout, token ceiling) are the env vars every vision recognizer reads.
"""
from __future__ import annotations

import base64
import io
import os
from typing import Any

from PIL import Image

from scanlation_sdk.contracts import Region
from scanlation_sdk.http_engine import HttpEngineBase
from scanlation_sdk.local_engine import DOWNSCALE_MODES, downscale_to_cap, to_rgb

PROMPT = (
    "Recognize all Japanese text in this manga image crop. "
    "Return only the exact Japanese text. Preserve punctuation. Do not translate or explain."
)


def recognize_http_timeout() -> float:
    """Per-crop budget (seconds) — SCANLATION_RECOGNIZE_HTTP_TIMEOUT (default 120). Long
    because the first call to an idle server also waits for the model to load."""
    return float(os.getenv("SCANLATION_RECOGNIZE_HTTP_TIMEOUT", "120"))


def recognize_max_tokens() -> int:
    """Output-token ceiling per crop — SCANLATION_RECOGNIZE_MAX_TOKENS (default 256, the
    model card's figure). A runaway brake: a drawn-out あああ can repeat until it is hit.
    Real crops stay under 50 tokens."""
    return int(os.getenv("SCANLATION_RECOGNIZE_MAX_TOKENS", "256"))


class PaddleOcrVlMangaYomiframeRecognizer(HttpEngineBase):
    name = "PaddleOCR-VL-1.8-manga-yomiframe-v2"
    display_name = "PaddleOCR-VL-1.8 manga v2 (YomiFrame)"
    homepage = "https://huggingface.co/SkyGazerZ/PaddleOCR-VL-1.8-manga-yomiframe-v2-GGUF"
    description = ("PaddleOCR-VL-1.8 manga fine-tune, v2. Fewest misreads, hand lettering included. "
                   "Japanese only. Needs its own llama-server (GGUF + mmproj) running. "
                   "Non-commercial use only (CC BY-NC-SA 4.0).")
    ENDPOINT_ENV = "LLAMACPP_YOMIFRAME_ENDPOINT"
    DEFAULT_ENDPOINT = "http://127.0.0.1:8092"
    ROLE_LABEL = "recognizer"
    OPTION_SCHEMA = {
        "max_pixels": {"type": int,
                       "default": int(os.environ.get("SCANLATION_RECOGNIZE_MAX_PIXELS", "300000")),
                       "description": "Downscale crops above this many pixels before recognition to cut vision tokens. 0 = off."},
        "downscale_mode": {"type": str,
                           "default": os.environ.get("SCANLATION_RECOGNIZE_DOWNSCALE_MODE", "box"),
                           "choices": list(DOWNSCALE_MODES),
                           "description": "How to downscale when max_pixels applies (box recommended — pow2 overshoots)."},
    }
    SUPPORTED_SRC = ["ja"]

    def _timeout(self) -> float:
        return recognize_http_timeout()

    def _models_url(self) -> str:
        return f"{self.endpoint}/v1/models"

    def _parse_models(self, payload: dict) -> list[str]:
        return [m["id"] for m in payload.get("data", []) if m.get("id")]

    def _body(self, crop: Image.Image) -> dict:
        """One user message: the crop as a data: URI, then the prompt. PNG (lossless),
        because a JPEG's ringing lands on the thin strokes and small kana."""
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": PROMPT},
            ]}],
            "temperature": 0,  # one deterministic reading of the pixels
            "max_tokens": recognize_max_tokens(),
            "stream": False,
        }

    def recognize(self, crop: Image.Image, region: Region, options: dict[str, Any]) -> str:
        """One crop -> its text. ``crop`` is already deskewed upright by the pipeline;
        the cap is applied before upload, so it also shrinks what goes over the wire."""
        options = self.resolve_options(options)
        crop = downscale_to_cap(to_rgb(crop), options["max_pixels"], options["downscale_mode"])
        data = self._post("/v1/chat/completions", self._body(crop))
        return ((data.get("choices") or [{}])[0].get("message", {}).get("content", "") or "").strip()
