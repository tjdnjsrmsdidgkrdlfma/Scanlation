"""Tests for scanlation-comic-text-and-bubble-detector. Self-contained: they
instantiate the plugin / postprocess directly (no server core).
Everything is model-free except the smoke test, which self-skips unless onnxruntime
and the weights are present. Run: python -m tests (from
packages/scanlation-comic-text-and-bubble-detector/)."""
