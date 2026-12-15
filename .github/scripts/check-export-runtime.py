"""Verify the installed Linux export stack in the native venv and model-tools image."""

import onnxruntime
import spandrel
import torch
import torchvision

if torch.version.cuda is not None or not torch.__version__.endswith("+cpu"):
    raise SystemExit(
        f"Expected a CPU-only torch build, got {torch.__version__} (CUDA {torch.version.cuda})"
    )
if not torchvision.__version__.endswith("+cpu"):
    raise SystemExit(f"Expected a CPU-only torchvision build, got {torchvision.__version__}")

print(f"torch={torch.__version__} torchvision={torchvision.__version__}")
print(f"Imported {spandrel.__name__} and {onnxruntime.__name__}")
