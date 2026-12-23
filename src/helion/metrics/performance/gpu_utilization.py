"""Non-blocking background NVML GPU utilization performance metric."""

import threading
from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("gpu_utilization")
class GpuUtilization(Metric):
    """Polls NVML in a daemon thread so GPU logging never stalls training.

    Gracefully acts as a no-op when CUDA or NVML is unavailable.
    """

    def __init__(self, gpu_poll_seconds: float = 2.0, device_index: int = 0) -> None:
        """Configure polling interval and target GPU index."""
        if gpu_poll_seconds <= 0.0:
            raise ValueError(f"gpu_poll_seconds must be > 0, got {gpu_poll_seconds}.")
        if device_index < 0:
            raise ValueError(f"device_index must be >= 0, got {device_index}.")
        self.gpu_poll_seconds = gpu_poll_seconds
        self.device_index = device_index
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml_module: Any = None
        self._handle: Any = None
        self._util_samples: list[float] = []
        self._mem_samples: list[float] = []

    def _init_nvml(self) -> bool:
        """Try to initialize NVML and open handle for ``device_index``."""
        try:
            import pynvml

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml_module = pynvml
            return True
        except Exception:
            self._nvml_module = None
            self._handle = None
            return False

    def _poll_loop(self) -> None:
        """Background daemon loop reading NVML utilization without blocking training."""
        while not self._stop_event.is_set():
            try:
                rates = self._nvml_module.nvmlDeviceGetUtilizationRates(self._handle)
                mem = self._nvml_module.nvmlDeviceGetMemoryInfo(self._handle)
                with self._lock:
                    self._util_samples.append(float(rates.gpu))
                    self._mem_samples.append(float(mem.used) / (1024.0 * 1024.0))
            except Exception:
                break
            self._stop_event.wait(self.gpu_poll_seconds)

    def start(self) -> None:
        """Start the background NVML polling thread if NVML is available."""
        if self._thread is not None and self._thread.is_alive():
            return
        if not self._init_nvml():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="helion-nvml-poller",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the background polling thread and release NVML resources."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(1.0, self.gpu_poll_seconds + 0.5))
        self._thread = None
        if self._nvml_module is not None:
            try:
                self._nvml_module.nvmlShutdown()
            except Exception:
                pass
            self._nvml_module = None
            self._handle = None

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Accept optional injected samples or lazily ensure background polling."""
        util = batch_outputs.get("gpu_utilization_pct")
        mem = batch_outputs.get("gpu_memory_used_mb")
        if util is not None or mem is not None:
            with self._lock:
                if util is not None:
                    self._util_samples.append(float(util))
                if mem is not None:
                    self._mem_samples.append(float(mem))

    def compute(self) -> dict[str, float]:
        """Return ``{"gpu_utilization_pct": ..., "gpu_memory_used_mb": ...}`` or ``{}``."""
        with self._lock:
            result: dict[str, float] = {}
            if self._util_samples:
                result["gpu_utilization_pct"] = sum(self._util_samples) / len(self._util_samples)
            if self._mem_samples:
                result["gpu_memory_used_mb"] = sum(self._mem_samples) / len(self._mem_samples)
            return result

    def reset(self) -> None:
        """Clear buffered NVML samples."""
        with self._lock:
            self._util_samples.clear()
            self._mem_samples.clear()
