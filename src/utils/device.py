import os
from typing import Optional, Tuple

import torch


def _tpu_env_hint() -> bool:
    return any(
        os.environ.get(k)
        for k in ("COLAB_TPU_ADDR", "TPU_NAME", "XRT_TPU_CONFIG")
    ) or os.environ.get("PJRT_DEVICE", "").upper() == "TPU"


def get_device(device: str = "auto") -> Tuple[torch.device, Optional[object]]:
    """
    Resolve a torch device and (optionally) return torch_xla's xla_model module.

    Returns:
        (device, xm)
        - device: torch.device, potentially an XLA device.
        - xm: torch_xla.core.xla_model module if on TPU, else None.
    """
    device = (device or "auto").lower()

    if device == "cpu":
        return torch.device("cpu"), None
    if device == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu"), None
    if device in {"tpu", "xla"}:
        from torch_xla.core import xla_model as xm  # type: ignore

        return xm.xla_device(), xm

    # auto
    if _tpu_env_hint():
        try:
            from torch_xla.core import xla_model as xm  # type: ignore

            return xm.xla_device(), xm
        except Exception:
            pass

    if torch.cuda.is_available():
        return torch.device("cuda"), None
    return torch.device("cpu"), None

