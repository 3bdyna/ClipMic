"""ClipMic Live AI Voice Changer worker package.

The modules in this package run inside the isolated AI virtual environment
(%LOCALAPPDATA%\\ClipMic\\ai\\venv) except for :mod:`ai_worker.ipc`, which is
stdlib+numpy only and is shared with the main ClipMic process.

Keep this module free of heavy imports: importing ``ai_worker`` must never pull
in torch/onnxruntime, otherwise the main application would pay the cost.
"""

__all__ = ["ipc", "dsp", "rvc_engine", "worker"]
