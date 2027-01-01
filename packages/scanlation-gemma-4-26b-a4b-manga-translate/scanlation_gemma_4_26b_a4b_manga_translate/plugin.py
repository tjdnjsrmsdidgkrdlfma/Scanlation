"""Gemma 4 26B A4B Manga Translate — translation that sees the page.

A Gemma 4 26B-A4B fine-tune for translating comic pages. The page image goes in with
the page's texts, which settles what the text alone can't (高い: tall or expensive?).
Without the image it is no better than the stock model, so the image is the point of
this engine; the comparison is in tools/translate-quality.md.

Served by a ``llama-server`` holding the model AND its mmproj, over
``/v1/chat/completions``. The endpoint is the same LLAMACPP_ENDPOINT the llama.cpp
translator uses: one card holds one translation model, so only one of their servers is
up at a time. Prompt, batch JSON shape and per-text fallback are the SDK's.

The image comes before the texts in the request, and llama-server picks up a prompt where
an earlier one agrees with it. So ``prepare_page`` has it read the image while the texts
are still being recognized, which leaves 0.4s of reading to the translation itself
instead of 1.5s (a 420x1200 strip) to 3s (a spread).
"""
from __future__ import annotations

import base64
import io
import os
from typing import Any

from PIL import Image

from scanlation_sdk.http_translator import COMMON_LLM_OPTIONS, HttpTranslatorBase
from scanlation_sdk.prompt import DEFAULT_SYSTEM_PROMPT, batch_prompt_head

# Where translate_page hands the encoded page to _body, through the per-call options.
_PAGE = "page_image_url"


def page_translate_http_timeout() -> float:
    """Per-request budget (seconds) — SCANLATION_PAGE_TRANSLATE_HTTP_TIMEOUT (default 60).
    Far longer than a text-only translation's: pages sent together wait on each other for
    the image (30s was measured with four in flight), and giving up early costs more than
    waiting — the per-text fallback reads the whole image again for every text."""
    return float(os.getenv("SCANLATION_PAGE_TRANSLATE_HTTP_TIMEOUT", "60"))


def _data_url(page: Image.Image, max_side: int) -> str:
    page = page.convert("RGB")
    scale = max_side / max(page.size) if max_side else 1
    if scale < 1:
        page = page.resize((max(1, int(page.width * scale)), max(1, int(page.height * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    page.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class Gemma4MangaTranslator(HttpTranslatorBase):
    name = "gemma-4-26b-a4b-manga-translate"
    display_name = "Gemma 4 26B A4B Manga Translate"
    homepage = "https://huggingface.co/perennialtech/gemma-4-26b-a4b-manga-translate-gguf"
    description = ("Gemma 4 26B-A4B manga fine-tune that reads the page image along with its texts. "
                   "Fewest mistranslations, slower per page. Needs a llama-server holding it with its mmproj.")
    ENDPOINT_ENV = "LLAMACPP_ENDPOINT"
    DEFAULT_ENDPOINT = "http://127.0.0.1:8080"
    OPTION_SCHEMA = {
        "model": {"type": str, "default": name, "description": "Model id sent with the request. llama-server ignores it and serves the model it was launched with."},
        "page_max_side": {"type": int, "default": 1200, "description": "Downscale the page image so its longer side is at most this many pixels before sending it. Smaller is faster but reads the page less well. 0 = send it as is."},
        **COMMON_LLM_OPTIONS,  # temperature, seed, top_p
        "dry_multiplier": {"type": float, "default": 0.8, "description": "DRY repetition-penalty strength (0 = off). Stops runaway repetition loops (e.g. an SFX translated as one endlessly repeated syllable) that the batch JSON grammar can't stop."},
    }

    def _timeout(self) -> float:
        return page_translate_http_timeout()

    def _models_url(self) -> str:
        return f"{self.endpoint}/v1/models"

    def _parse_models(self, payload: dict) -> list[str]:
        return [m["id"] for m in payload.get("data", []) if m.get("id")]

    def translate_page(
        self, texts: list[str], page: Image.Image, src: str, dst: str, options: dict[str, Any]
    ) -> list[str]:
        """translate_batch with the page in view — of the per-text fallback too."""
        if not any(t.strip() for t in texts):
            return self.translate_batch(texts, src, dst, options)  # no model call: skip the encode
        max_side = self.resolve_options(options)["page_max_side"]
        return self.translate_batch(texts, src, dst, {**options, _PAGE: _data_url(page, max_side)})

    def prepare_page(self, page: Image.Image, src: str, dst: str, options: dict[str, Any]) -> None:
        """Have the server read translate_page's request up to where the texts begin."""
        options = self.resolve_options(options)
        system = options.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
        body = self._body(system, batch_prompt_head(src, dst, options.get("context", "")),
                          {**options, _PAGE: _data_url(page, options["page_max_side"])})
        body["max_tokens"] = 0
        # The server can only resume a few tokens short of where this prompt ends. With the
        # template's "now answer" tail on it, that point is past the last shared token and
        # the image is read all over again.
        body["add_generation_prompt"] = False
        self._post("/v1/chat/completions", body)

    def encode_page(self, page: Image.Image, options: dict[str, Any]) -> None:
        """Have the server run the vision encoder on the page, and keep the result for
        translate_page's request. Needs deploy/llama.cpp-encode-ahead.patch: a stock
        llama-server ignores the flag and only counts the tokens."""
        options = self.resolve_options(options)
        body = self._body("", "", {**options, _PAGE: _data_url(page, options["page_max_side"])})
        body["encode_media"] = True
        self._post("/v1/chat/completions/input_tokens", body)

    def _body(self, system: str, prompt: str, options: dict) -> dict:
        content: Any = prompt
        if options.get(_PAGE):
            content = [
                {"type": "image_url", "image_url": {"url": options[_PAGE]}},
                {"type": "text", "text": prompt},
            ]
        return {
            "model": options["model"],
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "temperature": options["temperature"],
            "top_p": options["top_p"],
            "seed": options["seed"],
            "dry_multiplier": options["dry_multiplier"],
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},  # tuned for non-thinking decoding
        }

    def _extract(self, data: dict) -> str:
        return ((data.get("choices") or [{}])[0].get("message", {}).get("content", "") or "").strip()

    def _translate(self, model: str, system: str, prompt: str, options: dict) -> str:
        return self._extract(self._post("/v1/chat/completions", self._body(system, prompt, options)))

    def _translate_batch_call(self, model: str, system: str, prompt: str, schema: dict, options: dict) -> str:
        body = self._body(system, prompt, options)
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "translations", "schema": schema, "strict": True},
        }
        return self._extract(self._post("/v1/chat/completions", body))
