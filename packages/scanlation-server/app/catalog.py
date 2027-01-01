"""The catalog of *installable* plugins, keyed by engine name — a small static manifest.

It can't come from entry_points (those only list *installed* engines) nor from
the source (the core image ships none), so the set of plugins /admin can offer
to install is hardcoded here. Installed engines are still discovered purely via
entry_points in the registry; this manifest only drives the install UI.

Separated from ``plugins_install`` (the pip/weights machinery) so the "what can
be installed" data and the "how to install it" logic don't sit in one file.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# name = registry/engine name; package = pip/dist name (and the packages/<package>
# subdir). Installed engines are found via entry_points; this only lists what
# /admin can offer to install.
_CATALOG: dict[str, dict] = {
    "comic-text-and-bubble-detector": {
        "package": "scanlation-comic-text-and-bubble-detector",
        "display_name": "comic-text-and-bubble-detector",
        "roles": ["detector"],
        "description": "RT-DETRv2 (ogkalu/comic-text-and-bubble-detector) comic/manga text & bubble detector. Runs on CPU. 172MB.",
        # torch: the pip index is chosen at install time from the /admin backend
        # setting (CPU wheel by default; GPU auto-picks CUDA/ROCm by vendor). See
        # catalog() + plugins_install._torch_pip_args.
        "torch": True,
    },
    "manga-ocr": {
        "package": "scanlation-manga-ocr",
        "display_name": "Manga OCR",
        "roles": ["recognizer"],
        "description": "ViT-encoder/BERT-decoder Japanese OCR. Fast, solid accuracy. Runs on CPU. 400MB.",
        "torch": True,   # torch index chosen at install time (see catalog / _torch_pip_args)
    },
    "PaddleOCR-VL-For-Manga": {
        "package": "scanlation-paddleocr-vl-for-manga",
        "display_name": "PaddleOCR-VL-For-Manga",
        "roles": ["recognizer"],
        "description": "PaddleOCR-VL manga fine-tune (0.9B VLM). Best accuracy. Needs a GPU. 1.8GB.",
        "torch": True,   # torch index chosen at install time (see catalog / _torch_pip_args)
    },
    "PaddleOCR-VL-1.8-manga-yomiframe-v2": {
        "package": "scanlation-paddleocr-vl-1-8-manga-yomiframe-v2",
        "display_name": "PaddleOCR-VL-1.8 manga v2 (YomiFrame)",
        "roles": ["recognizer"],
        "description": "PaddleOCR-VL-1.8 manga fine-tune, v2. Fewest misreads, hand lettering included. Japanese only. Needs its own llama-server (GGUF + mmproj) running. Non-commercial use only (CC BY-NC-SA 4.0).",
        "pip_args": [],
    },
    "Ollama": {
        "package": "scanlation-ollama",
        "display_name": "Ollama",
        "roles": ["translator"],
        "description": "LLM translation via a local ollama server (must be running, model selected in /admin).",
        "pip_args": [],
    },
    "llama.cpp": {
        "package": "scanlation-llama-cpp",
        "display_name": "llama.cpp",
        # One package, two engines against SEPARATE llama-server instances: an LLM for
        # translation, a vision model (+ mmproj) for recognition.
        "roles": ["translator", "recognizer"],
        "description": "Translation and text recognition via OpenAI-compatible /v1 servers (llama.cpp, vllm, LM Studio…; must be running). Each llama-server serves one model, fixed at launch by -hf — /admin can't swap it.",
        "pip_args": [],
    },
    "gemma-4-26b-a4b-manga-translate": {
        "package": "scanlation-gemma-4-26b-a4b-manga-translate",
        "display_name": "Gemma 4 26B A4B Manga Translate",
        "roles": ["translator"],
        "description": "Gemma 4 26B-A4B manga fine-tune that reads the page image along with its texts. Fewest mistranslations, slower per page. Needs a llama-server holding it with its mmproj.",
        "pip_args": [],
    },
}


@dataclass
class CatalogEntry:
    name: str                       # engine name = registry key (e.g. "comic-text-and-bubble-detector")
    package: str                    # pip/dist name (e.g. "scanlation-comic-text-and-bubble-detector")
    display_name: str = ""          # human-readable name shown before install
    description: str = ""
    roles: list[str] = field(default_factory=list)
    pip_args: list[str] = field(default_factory=list)
    torch: bool = False             # depends on torch -> install splices the backend's torch index


def catalog() -> dict[str, CatalogEntry]:
    """The static manifest of installable plugins, keyed by engine name."""
    return {
        name: CatalogEntry(
            name=name,
            package=spec["package"],
            display_name=spec.get("display_name") or name,
            description=spec["description"],
            roles=list(spec["roles"]),
            pip_args=list(spec.get("pip_args", [])),
            torch=spec.get("torch", False),
        )
        for name, spec in _CATALOG.items()
    }
