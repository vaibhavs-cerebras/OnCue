"""Sample a single Windows child process while a benchmark runs."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import os
import re
import threading


_GPU_INSTANCE = re.compile(
    r"pid_(\d+)_luid_(0x[\da-f]{8}_0x[\da-f]{8})_phys_(\d+)(?:#\d+)?",
    re.IGNORECASE,
)
_PDH_MORE_DATA = 0x800007D2
_PDH_FMT_LARGE = 0x400
_PDH_VALID_DATA = (0, 1)


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("page_fault_count", wintypes.DWORD),
        ("peak_working_set_size", ctypes.c_size_t),
        ("working_set_size", ctypes.c_size_t),
        ("quota_peak_paged_pool_usage", ctypes.c_size_t),
        ("quota_paged_pool_usage", ctypes.c_size_t),
        ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
        ("quota_non_paged_pool_usage", ctypes.c_size_t),
        ("pagefile_usage", ctypes.c_size_t),
        ("peak_pagefile_usage", ctypes.c_size_t),
    ]


class _FormattedValueUnion(ctypes.Union):
    _fields_ = [
        ("long_value", wintypes.LONG),
        ("double_value", ctypes.c_double),
        ("large_value", ctypes.c_longlong),
        ("ansi_string_value", wintypes.LPSTR),
        ("wide_string_value", wintypes.LPWSTR),
    ]


class _FormattedValue(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("value", _FormattedValueUnion)]


class _FormattedItem(ctypes.Structure):
    _fields_ = [("name", wintypes.LPWSTR), ("value", _FormattedValue)]


def _bind(library, name, argtypes, restype):
    function = getattr(library, name)
    function.argtypes = argtypes
    function.restype = restype
    return function


class _WorkingSet:
    def __init__(self, pid: int):
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = _bind(
            kernel32,
            "OpenProcess",
            [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD],
            wintypes.HANDLE,
        )
        self._close_handle = _bind(
            kernel32, "CloseHandle", [wintypes.HANDLE], wintypes.BOOL
        )
        self._read = _bind(
            kernel32,
            "K32GetProcessMemoryInfo",
            [wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCounters), wintypes.DWORD],
            wintypes.BOOL,
        )
        process_query_limited_information = 0x1000
        self._handle = open_process(process_query_limited_information, False, pid)
        self._counters = _ProcessMemoryCounters()
        self._counters.cb = ctypes.sizeof(self._counters)

    def sample(self) -> tuple[int, int] | None:
        if not self._handle or not self._read(
            self._handle, ctypes.byref(self._counters), self._counters.cb
        ):
            return None
        return self._counters.working_set_size, self._counters.peak_working_set_size

    def close(self) -> None:
        if self._handle:
            self._close_handle(self._handle)
            self._handle = None


class _DedicatedGpuMemory:
    def __init__(self, pid: int, adapter_luid: str | None):
        self._pid = pid
        self._adapter_luid = adapter_luid
        self._query = wintypes.HANDLE()
        self._counter = wintypes.HANDLE()
        self._buffer = None
        self.unavailable_status = "counter_unavailable"

        pdh = ctypes.WinDLL("pdh")
        open_query = _bind(
            pdh,
            "PdhOpenQueryW",
            [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)],
            wintypes.LONG,
        )
        add_counter = _bind(
            pdh,
            "PdhAddEnglishCounterW",
            [
                wintypes.HANDLE,
                wintypes.LPCWSTR,
                ctypes.c_size_t,
                ctypes.POINTER(wintypes.HANDLE),
            ],
            wintypes.LONG,
        )
        self._collect = _bind(
            pdh, "PdhCollectQueryData", [wintypes.HANDLE], wintypes.LONG
        )
        self._get_array = _bind(
            pdh,
            "PdhGetFormattedCounterArrayW",
            [
                wintypes.HANDLE,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(wintypes.DWORD),
                ctypes.c_void_p,
            ],
            wintypes.LONG,
        )
        self._close_query = _bind(
            pdh, "PdhCloseQuery", [wintypes.HANDLE], wintypes.LONG
        )

        if open_query(None, 0, ctypes.byref(self._query)) != 0:
            return
        if add_counter(
            self._query,
            r"\GPU Process Memory(*)\Dedicated Usage",
            0,
            ctypes.byref(self._counter),
        ) != 0:
            self.close()
            return
        self.unavailable_status = "no_matching_samples"

    def sample(self) -> int | None:
        if not self._query or self._collect(self._query) != 0:
            return None

        entry_count = wintypes.DWORD()
        for _ in range(3):
            size = wintypes.DWORD(len(self._buffer) if self._buffer is not None else 0)
            status = self._get_array(
                self._counter,
                _PDH_FMT_LARGE,
                ctypes.byref(size),
                ctypes.byref(entry_count),
                self._buffer,
            )
            if status == 0:
                break
            if (status & 0xFFFFFFFF) != _PDH_MORE_DATA or not size.value:
                return None
            self._buffer = ctypes.create_string_buffer(size.value)
        else:
            return None

        if not entry_count.value or self._buffer is None:
            return None
        entries = (_FormattedItem * entry_count.value).from_buffer(self._buffer)
        values = {}
        for entry in entries:
            instance = _GPU_INSTANCE.fullmatch(entry.name or "")
            if instance is None or entry.value.status not in _PDH_VALID_DATA:
                continue
            pid, luid, node = instance.groups()
            luid = luid.lower()
            if int(pid) != self._pid or (
                self._adapter_luid is not None and luid != self._adapter_luid
            ):
                continue
            dedicated_bytes = entry.value.value.large_value
            if dedicated_bytes >= 0:
                # PDH may suffix duplicate instances. Each physical node counts once.
                key = (luid, int(node))
                values[key] = max(values.get(key, 0), dedicated_bytes)
        return sum(values.values()) if values else None

    def close(self) -> None:
        if self._query:
            self._close_query(self._query)
            self._query = wintypes.HANDLE()
            self._counter = wintypes.HANDLE()


@dataclass
class _Samples:
    peak_working_set: int | None = None
    peak_dedicated_gpu: int | None = None
    working_set_sample_count: int = 0
    dedicated_gpu_sample_count: int = 0

    def record(self, working_set: int | None, dedicated_gpu: int | None) -> None:
        if working_set is not None:
            self.peak_working_set = max(self.peak_working_set or 0, working_set)
            self.working_set_sample_count += 1
        if dedicated_gpu is not None:
            self.peak_dedicated_gpu = max(self.peak_dedicated_gpu or 0, dedicated_gpu)
            self.dedicated_gpu_sample_count += 1

    def as_report(self, gpu_unavailable_status: str) -> dict:
        if self.peak_dedicated_gpu is None:
            gpu_status = gpu_unavailable_status
        elif self.peak_dedicated_gpu == 0:
            gpu_status = "zero_only"
        else:
            gpu_status = "measured"
        return {
            "peak_process_working_set_bytes": self.peak_working_set,
            "peak_process_dedicated_gpu_bytes": self.peak_dedicated_gpu or None,
            "process_working_set_sample_count": self.working_set_sample_count,
            "process_dedicated_gpu_sample_count": self.dedicated_gpu_sample_count,
            "gpu_memory_status": gpu_status,
        }


class MemoryMonitor:
    """Measure sampled working-set and dedicated GPU peaks for one PID.

    GPU readings come from Windows' per-process WDDM counters. A missing or
    zero-only dedicated GPU result is None because it cannot verify VRAM
    usage for an inference run on a discrete GPU.
    """

    def __init__(
        self,
        pid: int,
        interval_seconds: float = 0.05,
        gpu_adapter_luid: str | None = None,
    ):
        if not 0 < pid <= 0xFFFFFFFF:
            raise ValueError("pid must be a positive Windows process ID")
        if not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError("interval_seconds must be finite and positive")
        if gpu_adapter_luid is not None:
            gpu_adapter_luid = gpu_adapter_luid.lower()
            if re.fullmatch(r"0x[\da-f]{8}_0x[\da-f]{8}", gpu_adapter_luid) is None:
                raise ValueError("gpu_adapter_luid must use 0xHHHHHHHH_0xLLLLLLLL")

        self._pid = pid
        self._interval_seconds = interval_seconds
        self._adapter_luid = gpu_adapter_luid
        self._phases = {"load": _Samples(), "request": _Samples()}
        self._phase = "load"
        self._whole_run = _Samples()
        self._peak_working_set_lifetime = None
        self._working_set = None
        self._gpu_memory = None
        self._gpu_status = "unsupported_os" if os.name != "nt" else "counter_unavailable"
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self) -> MemoryMonitor:
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("a memory monitor can only be entered once")
            if os.name == "nt":
                try:
                    self._working_set = _WorkingSet(self._pid)
                except (OSError, AttributeError):
                    pass
                try:
                    self._gpu_memory = _DedicatedGpuMemory(self._pid, self._adapter_luid)
                    self._gpu_status = self._gpu_memory.unavailable_status
                except (OSError, AttributeError):
                    pass
            self._sample_locked()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._stop.set()
        self._thread.join()
        with self._lock:
            self._sample_locked()
            if self._working_set is not None:
                self._working_set.close()
            if self._gpu_memory is not None:
                self._gpu_memory.close()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_seconds):
            with self._lock:
                if not self._stop.is_set():
                    self._sample_locked()

    def _sample_locked(self) -> None:
        process_sample = self._working_set.sample() if self._working_set is not None else None
        working_set = None
        if process_sample is not None:
            working_set, lifetime_peak = process_sample
            self._peak_working_set_lifetime = max(
                self._peak_working_set_lifetime or 0, lifetime_peak
            )
        dedicated_gpu = (
            self._gpu_memory.sample() if self._gpu_memory is not None else None
        )
        self._whole_run.record(working_set, dedicated_gpu)
        self._phases[self._phase].record(working_set, dedicated_gpu)

    def set_phase(self, phase: str) -> None:
        if phase not in self._phases:
            raise ValueError(f"Unknown memory monitor phase {phase!r}")
        with self._lock:
            if self._phase != phase:
                if self._thread is not None and not self._stop.is_set():
                    self._sample_locked()
                self._phase = phase
                if self._thread is not None and not self._stop.is_set():
                    self._sample_locked()

    def report(self) -> dict:
        with self._lock:
            return {
                "sample_interval_seconds": self._interval_seconds,
                **self._whole_run.as_report(self._gpu_status),
                "peak_process_working_set_lifetime_bytes": self._peak_working_set_lifetime,
                "phases": {
                    phase: samples.as_report(self._gpu_status)
                    for phase, samples in self._phases.items()
                },
            }
