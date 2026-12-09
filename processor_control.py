"""Apply the configured CPU budget to numerical and joblib runtimes."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_threadpool_limiter = None
_configured_processors = None
_torch_interop_processors = None


def read_config(path):
    """Read one standalone JSON or YAML configuration without numerical imports."""
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        config = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("For block-style YAML install PyYAML") from exc
        config = yaml.safe_load(text)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    return config


def configure_processors(processors):
    """Limit BLAS/OpenMP, joblib and an already imported PyTorch runtime."""
    global _configured_processors, _threadpool_limiter, _torch_interop_processors

    if isinstance(processors, bool) or not isinstance(processors, int) or processors < 1:
        raise ValueError("resources.processors must be a positive integer")
    if _torch_interop_processors not in (None, processors):
        raise RuntimeError(
            "PyTorch inter-op threads are already initialized with a different "
            "processor limit; use a separate process"
        )
    if _configured_processors == processors:
        torch = sys.modules.get("torch")
        if torch is not None:
            torch.set_num_threads(processors)
            if _torch_interop_processors is None:
                torch.set_num_interop_threads(processors)
                _torch_interop_processors = processors
        return

    for name in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "OPENBLAS_NUM_THREADS",
        "GOTO_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",
        "TBB_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
    ):
        os.environ[name] = str(processors)

    from threadpoolctl import threadpool_limits

    _threadpool_limiter = threadpool_limits(limits=processors)
    _configured_processors = processors

    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            torch.set_num_threads(processors)
            if _torch_interop_processors is None:
                torch.set_num_interop_threads(processors)
                _torch_interop_processors = processors
        except RuntimeError:
            pass
