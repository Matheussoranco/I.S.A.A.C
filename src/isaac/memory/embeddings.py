
from __future__ import annotations

from typing import Any

INSTALL_COMMAND = "isaac doctor --download-memory-model"


def model_installed() -> bool:
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2 as Model

    return (Model.DOWNLOAD_PATH / Model.EXTRACTED_FOLDER_NAME / "model.onnx").exists()


def download_model() -> None:
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2 as Model

    Model()(["test"])


def require_chromadb() -> Any:
    import chromadb

    if not model_installed():
        raise ImportError(f"the memory model is not installed. Run: {INSTALL_COMMAND}")
    return chromadb
