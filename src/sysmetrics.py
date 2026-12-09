"""Mesures de la machine pour le cockpit de suivi : processeur, carte graphique, mémoire.

Compteurs de performance Windows (PDH, ceux du Gestionnaire des tâches), lus par ctypes : aucune dépendance.
Un fil d'arrière-plan échantillonne chaque seconde et garde les 10 dernières minutes.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from collections import deque
from ctypes import wintypes

HISTORY_S = 600
_PDH_FMT_DOUBLE = 0x00000200
_PDH_MORE_DATA = 0x800007D2

COUNTERS = {
    "cpu": r"\Processor Information(_Total)\% Processor Utility",
    "gpu": r"\GPU Engine(*engtype_3D)\Utilization Percentage",
    "gpu_compute": r"\GPU Engine(*engtype_Compute)\Utilization Percentage",
    "gpu_shared": r"\GPU Adapter Memory(*)\Shared Usage",
    "gpu_dedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
    "committed": r"\Memory\Committed Bytes",
    "commit_limit": r"\Memory\Commit Limit",
    "available": r"\Memory\Available Bytes",
}


class _Item(ctypes.Structure):
    _fields_ = [("name", wintypes.LPWSTR), ("status", wintypes.DWORD), ("pad", wintypes.DWORD), ("value", ctypes.c_double)]


class _MemStatus(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD), ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]


def _total_ram() -> float:
    st = _MemStatus()
    st.length = ctypes.sizeof(_MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return float(st.total_phys)


class _Pdh:
    def __init__(self) -> None:
        self.pdh = ctypes.windll.pdh
        self.query = wintypes.HANDLE()
        if self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query)):
            raise OSError("PdhOpenQuery")
        self.handles: dict[str, wintypes.HANDLE] = {}
        for key, path in COUNTERS.items():
            h = wintypes.HANDLE()
            if self.pdh.PdhAddEnglishCounterW(self.query, path, None, ctypes.byref(h)) == 0:
                self.handles[key] = h
        self.pdh.PdhCollectQueryData(self.query)

    def _sum(self, handle) -> float | None:
        """Somme sur toutes les instances (moteurs 3D de chaque processus, adaptateurs…)."""
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        st = self.pdh.PdhGetFormattedCounterArrayW(handle, _PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(count), None)
        if st & 0xFFFFFFFF != _PDH_MORE_DATA:   # code d'état renvoyé en entier signé
            return None
        buf = (ctypes.c_byte * size.value)()
        if self.pdh.PdhGetFormattedCounterArrayW(handle, _PDH_FMT_DOUBLE, ctypes.byref(size), ctypes.byref(count), buf):
            return None
        items = ctypes.cast(buf, ctypes.POINTER(_Item))
        return sum(items[i].value for i in range(count.value) if items[i].status == 0)

    def sample(self) -> dict[str, float | None]:
        self.pdh.PdhCollectQueryData(self.query)
        return {k: self._sum(h) for k, h in self.handles.items()}


_history: deque[dict] = deque(maxlen=HISTORY_S)
_lock = threading.Lock()
_started = False
_ram_total = 0.0


def _loop() -> None:
    try:
        pdh = _Pdh()
    except OSError:
        return
    while True:
        time.sleep(1.0)
        try:
            s = pdh.sample()
        except OSError:
            continue
        gpu = max(s.get("gpu") or 0.0, s.get("gpu_compute") or 0.0)   # les calculs (ComfyUI, ONNX) passent par l'un ou l'autre
        point = {
            "t": round(time.time(), 1),
            "cpu": round(min(100.0, s.get("cpu") or 0.0), 1),
            "gpu": round(min(100.0, gpu), 1),
            "gpu_mem": round(((s.get("gpu_shared") or 0) + (s.get("gpu_dedicated") or 0)) / 1e9, 2),
            "ram": round((_ram_total - (s.get("available") or 0)) / 1e9, 2),
            "commit": round((s.get("committed") or 0) / 1e9, 2),
        }
        point["commit_limit"] = round((s.get("commit_limit") or 0) / 1e9, 1)
        with _lock:
            _history.append(point)


def start() -> None:
    global _started, _ram_total
    if _started or sys.platform != "win32":
        return
    _started = True
    _ram_total = _total_ram()
    threading.Thread(target=_loop, daemon=True, name="sysmetrics").start()


def snapshot(since: float = 0.0) -> dict:
    with _lock:
        points = [p for p in _history if p["t"] > since]
    return {"ram_total": round(_ram_total / 1e9, 1), "points": points}
