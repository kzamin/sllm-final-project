"""1 Hz NVML sampling of GPU utilisation, power and memory."""
from __future__ import annotations

import threading
import time


class GpuMonitor:
    def __init__(self) -> None:
        self.samples: list[tuple[float, float, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "GpuMonitor":
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            return self

        def loop() -> None:
            while not self._stop.is_set():
                t = time.time()
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
                    power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**30
                    self.samples.append((t, util, power, mem))
                except Exception:
                    pass
                self._stop.wait(1.0)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def summary(self, wall: float, output_tokens: int) -> dict:
        if not self.samples:
            return {"gpu_util_mean": None, "gpu_power_w_mean": None, "peak_gpu_gb": None,
                    "joules_per_output_token": None}
        n = len(self.samples)
        power = sum(s[2] for s in self.samples) / n
        return {"gpu_util_mean": sum(s[1] for s in self.samples) / n, "gpu_power_w_mean": power,
                "peak_gpu_gb": max(s[3] for s in self.samples),
                "joules_per_output_token": (power * wall / output_tokens) if output_tokens else None}
