from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import logging
import os
import shutil
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Callable, Optional

import comtypes
from comtypes import COMMETHOD, GUID, IUnknown
import numpy as np
import psutil
import sounddevice as sd

import paths

_log = logging.getLogger("clipmic.audio_buffer")


def _import_pyaudio():
    """Lazily import pyaudiowpatch only when legacy WASAPI loopback fallback is needed."""
    import pyaudiowpatch as pyaudio
    return pyaudio

# Minimal Windows Core Audio COM interfaces to inspect active playback sessions (apps/games)
CLSID_MMDeviceEnumerator = GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
IID_IAudioSessionManager2 = GUID("{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}")


class IAudioSessionControl(IUnknown):
    _iid_ = GUID("{F4B1A599-7266-4319-A8CA-E70ACB11E8CD}")
    _methods_ = [
        COMMETHOD([], ctypes.HRESULT, "GetState", (["out"], ctypes.POINTER(ctypes.c_int), "pRetVal")),
        COMMETHOD([], ctypes.HRESULT, "GetDisplayName", (["out"], ctypes.POINTER(ctypes.c_wchar_p), "pRetVal")),
        COMMETHOD([], ctypes.HRESULT, "SetDisplayName", (["in"], ctypes.c_wchar_p, "Value"), (["in"], ctypes.POINTER(GUID), "EventContext")),
        COMMETHOD([], ctypes.HRESULT, "GetIconPath", (["out"], ctypes.POINTER(ctypes.c_wchar_p), "pRetVal")),
        COMMETHOD([], ctypes.HRESULT, "SetIconPath", (["in"], ctypes.c_wchar_p, "Value"), (["in"], ctypes.POINTER(GUID), "EventContext")),
        COMMETHOD([], ctypes.HRESULT, "GetGroupingParam", (["out"], ctypes.POINTER(GUID), "pRetVal")),
        COMMETHOD([], ctypes.HRESULT, "SetGroupingParam", (["in"], ctypes.POINTER(GUID), "Override"), (["in"], ctypes.POINTER(GUID), "EventContext")),
        COMMETHOD([], ctypes.HRESULT, "RegisterAudioSessionNotification", (["in"], ctypes.c_void_p, "NewNotifications")),
        COMMETHOD([], ctypes.HRESULT, "UnregisterAudioSessionNotification", (["in"], ctypes.c_void_p, "NewNotifications")),
    ]


class IAudioSessionControl2(IAudioSessionControl):
    _iid_ = GUID("{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}")
    _methods_ = [
        COMMETHOD([], ctypes.HRESULT, "GetSessionIdentifier", (["out"], ctypes.POINTER(ctypes.c_wchar_p), "pRetVal")),
        COMMETHOD([], ctypes.HRESULT, "GetSessionInstanceIdentifier", (["out"], ctypes.POINTER(ctypes.c_wchar_p), "pRetVal")),
        COMMETHOD([], ctypes.HRESULT, "GetProcessId", (["out"], ctypes.POINTER(ctypes.c_uint32), "pRetVal")),
        COMMETHOD([], ctypes.HRESULT, "IsSystemSoundsSession"),
        COMMETHOD([], ctypes.HRESULT, "SetDuckingPreference", (["in"], ctypes.c_int, "optOut")),
    ]


class ISimpleAudioVolume(IUnknown):
    _iid_ = GUID("{87CE5498-68D6-44E5-9215-6DA47EF883D8}")
    _methods_ = [
        COMMETHOD([], ctypes.HRESULT, "SetMasterVolume", (["in"], ctypes.c_float, "fLevel"), (["in"], ctypes.POINTER(GUID), "EventContext")),
        COMMETHOD([], ctypes.HRESULT, "GetMasterVolume", (["out"], ctypes.POINTER(ctypes.c_float), "pfLevel")),
        COMMETHOD([], ctypes.HRESULT, "SetMute", (["in"], ctypes.c_int, "bMute"), (["in"], ctypes.POINTER(GUID), "EventContext")),
        COMMETHOD([], ctypes.HRESULT, "GetMute", (["out"], ctypes.POINTER(ctypes.c_int), "pbMute")),
    ]


class IAudioSessionEnumerator(IUnknown):
    _iid_ = GUID("{E2F5BB11-0570-40CA-ACDD-3AA01277DEE8}")
    _methods_ = [
        COMMETHOD([], ctypes.HRESULT, "GetCount", (["out"], ctypes.POINTER(ctypes.c_int), "SessionCount")),
        COMMETHOD([], ctypes.HRESULT, "GetSession", (["in"], ctypes.c_int, "SessionCount"), (["out"], ctypes.POINTER(ctypes.POINTER(IAudioSessionControl)), "Session")),
    ]


class IAudioSessionManager(IUnknown):
    _iid_ = GUID("{BFA971F1-4D5E-40BB-935E-967039BFBEE4}")
    _methods_ = [
        COMMETHOD([], ctypes.HRESULT, "GetAudioSessionControl", (["in"], ctypes.POINTER(GUID), "AudioSessionGuid"), (["in"], ctypes.c_uint32, "StreamFlags"), (["out"], ctypes.POINTER(ctypes.POINTER(IAudioSessionControl)), "SessionControl")),
        COMMETHOD([], ctypes.HRESULT, "GetSimpleAudioVolume", (["in"], ctypes.POINTER(GUID), "AudioSessionGuid"), (["in"], ctypes.c_uint32, "StreamFlags"), (["out"], ctypes.POINTER(ctypes.c_void_p), "AudioVolume")),
    ]


class IAudioSessionManager2(IAudioSessionManager):
    _iid_ = IID_IAudioSessionManager2
    _methods_ = [
        COMMETHOD([], ctypes.HRESULT, "GetSessionEnumerator", (["out"], ctypes.POINTER(ctypes.POINTER(IAudioSessionEnumerator)), "SessionEnum")),
        COMMETHOD([], ctypes.HRESULT, "RegisterSessionNotification", (["in"], ctypes.c_void_p, "SessionNotification")),
        COMMETHOD([], ctypes.HRESULT, "UnregisterSessionNotification", (["in"], ctypes.c_void_p, "SessionNotification")),
        COMMETHOD([], ctypes.HRESULT, "RegisterDuckNotification", (["in"], ctypes.c_wchar_p, "sessionID"), (["in"], ctypes.c_void_p, "duckNotification")),
        COMMETHOD([], ctypes.HRESULT, "UnregisterDuckNotification", (["in"], ctypes.c_void_p, "duckNotification")),
    ]


class IMMDevice(IUnknown):
    _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
    _methods_ = [
        COMMETHOD([], ctypes.HRESULT, "Activate", (["in"], ctypes.POINTER(GUID), "iid"), (["in"], ctypes.c_uint32, "dwClsCtx"), (["in"], ctypes.c_void_p, "pActivationParams"), (["out"], ctypes.POINTER(ctypes.c_void_p), "ppInterface")),
        COMMETHOD([], ctypes.HRESULT, "OpenPropertyStore", (["in"], ctypes.c_uint32, "stgmAccess"), (["out"], ctypes.POINTER(ctypes.c_void_p), "ppProperties")),
        COMMETHOD([], ctypes.HRESULT, "GetId", (["out"], ctypes.POINTER(ctypes.c_wchar_p), "ppstrId")),
        COMMETHOD([], ctypes.HRESULT, "GetState", (["out"], ctypes.POINTER(ctypes.c_uint32), "pdwState")),
    ]


class IMMDeviceCollection(IUnknown):
    _iid_ = GUID("{0BD7A1BE-7A1A-44DB-8397-CC5392387B5E}")
    _methods_ = [
        COMMETHOD([], ctypes.HRESULT, "GetCount", (["out"], ctypes.POINTER(ctypes.c_uint32), "pcDevices")),
        COMMETHOD([], ctypes.HRESULT, "Item", (["in"], ctypes.c_uint32, "nDevice"), (["out"], ctypes.POINTER(ctypes.POINTER(IMMDevice)), "ppDevice")),
    ]


class IMMDeviceEnumerator(IUnknown):
    _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    _methods_ = [
        COMMETHOD([], ctypes.HRESULT, "EnumAudioEndpoints", (["in"], ctypes.c_int, "dataFlow"), (["in"], ctypes.c_uint32, "dwStateMask"), (["out"], ctypes.POINTER(ctypes.POINTER(IMMDeviceCollection)), "ppDevices")),
        COMMETHOD([], ctypes.HRESULT, "GetDefaultAudioEndpoint", (["in"], ctypes.c_int, "dataFlow"), (["in"], ctypes.c_int, "role"), (["out"], ctypes.POINTER(ctypes.POINTER(IMMDevice)), "ppEndpoint")),
    ]


def get_default_render_device_id(role: int = 0) -> Optional[str]:
    """Return the Windows Core Audio endpoint ID of the default render device (0=eConsole, 2=eCommunications)."""
    coinit = False
    try:
        try:
            comtypes.CoInitialize()
            coinit = True
        except OSError:
            pass
        enum = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, comtypes.CLSCTX_ALL)
        dev = enum.GetDefaultAudioEndpoint(0, int(role))  # eRender
        ep_id = dev.GetId()
        return str(ep_id) if ep_id else None
    except Exception:
        return None
    finally:
        if coinit:
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass


def get_default_capture_device_id() -> Optional[str]:
    """Return the Windows Core Audio endpoint ID of the default capture (microphone) device."""
    coinit = False
    try:
        try:
            comtypes.CoInitialize()
            coinit = True
        except OSError:
            pass
        enum = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, comtypes.CLSCTX_ALL)
        dev = enum.GetDefaultAudioEndpoint(1, 0)  # eCapture, eConsole
        ep_id = dev.GetId()
        return str(ep_id) if ep_id else None
    except Exception:
        return None
    finally:
        if coinit:
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass


_FRIENDLY_APP_NAMES: dict[str, str] = {
    "discord": "Discord",
    "discordptb": "Discord",
    "discordcanary": "Discord",
    "chrome": "Chrome",
    "msedge": "Edge",
    "firefox": "Firefox",
    "brave": "Brave",
    "opera": "Opera",
    "vivaldi": "Vivaldi",
    "arc": "Arc",
    "spotify": "Spotify",
    "vlc": "VLC",
    "obs64": "OBS",
    "teams": "Teams",
    "ms-teams": "Teams",
    "telegram": "Telegram",
    "whatsapp": "WhatsApp",
    "steamwebhelper": "Steam",
    "steam": "Steam",
    "cs2": "CS2",
    "r5apex": "Apex Legends",
    "eldenring": "Elden Ring",
    "rocketleague": "Rocket League",
    "overwatch": "Overwatch",
    "leagueoflegends": "League of Legends",
    "valorant-win64-shipping": "Valorant",
    "fortniteclient-win64-shipping": "Fortnite",
}


def _clean_proc_name(raw: str) -> str:
    name = raw[:-4] if raw.lower().endswith(".exe") else raw
    low = name.lower()
    if low in _FRIENDLY_APP_NAMES:
        return _FRIENDLY_APP_NAMES[low]
    for suffix in ("-win64-shipping", "-wingdk-shipping", "_win64_shipping", "-shipping"):
        if low.endswith(suffix) and len(name) > len(suffix):
            name = name[:-len(suffix)]
            low = name.lower()
            break
    if low in _FRIENDLY_APP_NAMES:
        return _FRIENDLY_APP_NAMES[low]
    if name.islower() and len(name) > 2:
        return name.replace("_", " ").replace("-", " ").title()
    return name


class _ProcMeta:
    __slots__ = ("pid", "create_time", "root_pid", "app_key", "friendly", "exe_path", "has_game_dll", "last_seen_scan")

    def __init__(
        self,
        pid: int,
        create_time: float,
        root_pid: int,
        app_key: str,
        friendly: str,
        exe_path: str,
        last_seen_scan: int,
    ) -> None:
        self.pid = pid
        self.create_time = create_time
        self.root_pid = root_pid
        self.app_key = app_key
        self.friendly = friendly
        self.exe_path = exe_path
        self.has_game_dll: Optional[bool] = None
        self.last_seen_scan = last_seen_scan


class _ProcessMetaCache:
    """Thread-safe cache of psutil process metadata and game-DLL checks keyed by (pid, create_time)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_key: dict[tuple[int, float], _ProcMeta] = {}
        self._pid_to_proc: dict[int, tuple[psutil.Process, float]] = {}
        self._scan_gen: int = 0
        self.hits: int = 0
        self.misses: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_key)

    def clear(self) -> None:
        with self._lock:
            self._by_key.clear()
            self._pid_to_proc.clear()

    def pid_alive(self, pid: int) -> bool:
        with self._lock:
            cached = self._pid_to_proc.get(pid)
        if cached is not None:
            proc, ct = cached
            try:
                if proc.is_running():
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                pass
            with self._lock:
                if self._pid_to_proc.get(pid) == cached:
                    self._pid_to_proc.pop(pid, None)
                self._by_key.pop((pid, ct), None)
            return False
        return bool(psutil.pid_exists(pid))

    def resolve(self, pid: int) -> Optional[tuple[int, str, str, str]]:
        """Return cached (root_pid, app_key, friendly_name, exe_path) for pid."""
        with self._lock:
            cached = self._pid_to_proc.get(pid)
        if cached is not None:
            proc, ct = cached
            try:
                alive = proc.is_running()
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                alive = False
            if alive:
                with self._lock:
                    meta = self._by_key.get((pid, ct))
                    if meta is not None:
                        meta.last_seen_scan = self._scan_gen
                        self.hits += 1
                        return meta.root_pid, meta.app_key, meta.friendly, meta.exe_path
            else:
                with self._lock:
                    if self._pid_to_proc.get(pid) == cached:
                        self._pid_to_proc.pop(pid, None)
                    self._by_key.pop((pid, ct), None)

        try:
            proc = psutil.Process(pid)
            ct = float(proc.create_time())
            raw_name = proc.name()
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            return None
        if not raw_name:
            return None

        target_exe_low = raw_name.lower()
        root_proc = proc
        # Walk up ancestor chain while parent shares the exact same executable (Chrome/Discord/Electron trees)
        for _ in range(12):
            try:
                parent = root_proc.parent()
                if parent is None or parent.pid <= 0 or parent.pid == root_proc.pid:
                    break
                if parent.name().lower() == target_exe_low:
                    root_proc = parent
                else:
                    break
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                break

        exe_path = ""
        try:
            exe_path = root_proc.exe() or ""
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            try:
                exe_path = proc.exe() or ""
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                exe_path = ""

        friendly = _clean_proc_name(raw_name)
        app_key = friendly.lower()
        root_pid = int(root_proc.pid)

        with self._lock:
            old = self._pid_to_proc.get(pid)
            if old is not None and old[1] != ct:
                self._by_key.pop((pid, old[1]), None)
            meta = _ProcMeta(pid, ct, root_pid, app_key, friendly, exe_path, self._scan_gen)
            self._by_key[(pid, ct)] = meta
            self._pid_to_proc[pid] = (proc, ct)
            self.misses += 1

        return root_pid, app_key, friendly, exe_path

    def has_game_gpu_module(self, pid: int) -> bool:
        """Cached per-(pid, create_time) check for 3D game/SDK DLLs."""
        with self._lock:
            cached = self._pid_to_proc.get(pid)
        if cached is not None:
            proc, ct = cached
            try:
                alive = proc.is_running()
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                alive = False
            if alive:
                with self._lock:
                    meta = self._by_key.get((pid, ct))
                    if meta is not None and meta.has_game_dll is not None:
                        meta.last_seen_scan = self._scan_gen
                        self.hits += 1
                        return meta.has_game_dll
                result = _has_game_gpu_module(pid)
                with self._lock:
                    meta = self._by_key.get((pid, ct))
                    if meta is not None:
                        meta.has_game_dll = result
                return result
            else:
                with self._lock:
                    if self._pid_to_proc.get(pid) == cached:
                        self._pid_to_proc.pop(pid, None)
                    self._by_key.pop((pid, ct), None)

        # Ensure metadata entry exists if process is accessible, then cache module check
        self.resolve(pid)
        with self._lock:
            cached2 = self._pid_to_proc.get(pid)
        result = _has_game_gpu_module(pid)
        if cached2 is not None:
            with self._lock:
                meta = self._by_key.get((pid, cached2[1]))
                if meta is not None:
                    meta.has_game_dll = result
        return result

    def prune(self, active_pids: Optional[set[int]] = None, max_stale_scans: int = 30) -> int:
        """Evict dead processes and entries unseen for >max_stale_scans cycles."""
        with self._lock:
            self._scan_gen += 1
            cur_gen = self._scan_gen
            snapshot_items = list(self._pid_to_proc.items())

        dead_keys: list[tuple[int, float]] = []
        for pid, (proc, ct) in snapshot_items:
            if active_pids is not None and pid in active_pids:
                continue
            try:
                alive = proc.is_running()
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                alive = False
            if not alive:
                dead_keys.append((pid, ct))
                continue
            with self._lock:
                meta = self._by_key.get((pid, ct))
                if meta is None or (cur_gen - meta.last_seen_scan) > max_stale_scans:
                    dead_keys.append((pid, ct))

        removed = 0
        with self._lock:
            for pid, ct in dead_keys:
                cur = self._pid_to_proc.get(pid)
                if cur is not None and cur[1] == ct:
                    self._pid_to_proc.pop(pid, None)
                if self._by_key.pop((pid, ct), None) is not None:
                    removed += 1
            # Clean any orphaned keys in _by_key
            live_keys = {(pid, ct) for pid, (_p, ct) in self._pid_to_proc.items()}
            for k in list(self._by_key.keys()):
                if k not in live_keys:
                    self._by_key.pop(k, None)
                    removed += 1
        return removed


_DEFAULT_PROC_CACHE = _ProcessMetaCache()


def _resolve_root_process(
    pid: int,
    proc_cache: Optional[_ProcessMetaCache] = None,
) -> Optional[tuple[int, str, str, str]]:
    """Return (root_pid, app_key, friendly_name, exe_path) grouping same-exe child trees."""
    cache = proc_cache if proc_cache is not None else _DEFAULT_PROC_CACHE
    return cache.resolve(pid)


def enumerate_active_audio_sessions(proc_cache: Optional[_ProcessMetaCache] = None) -> list[dict]:
    """Scan ALL active Windows render endpoints (TV, HDMI, speakers, headsets) for active app sessions.

    Returns grouped app dicts:
      {"key": str, "name": str, "root_pids": list[int], "pids": list[int], "exe_path": str}
    ClipMic's own process is always excluded.
    """
    cache = proc_cache if proc_cache is not None else _DEFAULT_PROC_CACHE
    my_pid = os.getpid()
    grouped: dict[str, dict] = {}
    seen_pids: set[int] = set()
    coinit = False
    try:
        try:
            comtypes.CoInitialize()
            coinit = True
        except OSError:
            pass
        enum = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, comtypes.CLSCTX_ALL)
        # eRender = 0, DEVICE_STATE_ACTIVE = 0x00000001
        devices = enum.EnumAudioEndpoints(0, 1)
        dev_count = int(devices.GetCount())
        for d_idx in range(dev_count):
            try:
                dev = devices.Item(d_idx)
                mgr_ptr = dev.Activate(ctypes.byref(IID_IAudioSessionManager2), comtypes.CLSCTX_ALL, None)
                mgr = ctypes.cast(mgr_ptr, ctypes.POINTER(IAudioSessionManager2))
                sess_enum = mgr.GetSessionEnumerator()
                s_count = int(sess_enum.GetCount())
            except Exception:
                continue

            for s_idx in range(s_count):
                try:
                    ctrl = sess_enum.GetSession(s_idx)
                    if int(ctrl.GetState()) != 1:  # AudioSessionStateActive
                        continue
                    ctrl2 = ctrl.QueryInterface(IAudioSessionControl2)
                    pid = int(ctrl2.GetProcessId())
                    if pid <= 0 or pid == my_pid:
                        continue
                    seen_pids.add(pid)
                    resolved = _resolve_root_process(pid, proc_cache=cache)
                    if resolved is None:
                        continue
                    root_pid, app_key, friendly, exe_path = resolved
                    if root_pid == my_pid:
                        continue
                    seen_pids.add(root_pid)
                    entry = grouped.get(app_key)
                    if entry is None:
                        grouped[app_key] = {
                            "key": app_key,
                            "name": friendly,
                            "root_pids": [root_pid],
                            "pids": [pid],
                            "exe_path": exe_path,
                        }
                    else:
                        if root_pid not in entry["root_pids"]:
                            entry["root_pids"].append(root_pid)
                        if pid not in entry["pids"]:
                            entry["pids"].append(pid)
                        if not entry["exe_path"] and exe_path:
                            entry["exe_path"] = exe_path
                except Exception:
                    continue
    except Exception:
        return []
    finally:
        if coinit:
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass
    cache.prune(seen_pids)
    return list(grouped.values())


def get_active_audio_sessions() -> list[str]:
    """Return deduplicated names of apps/games currently playing audio on any active render device."""
    return [s["name"] for s in enumerate_active_audio_sessions()]


def _collect_render_audio_sessions() -> list[dict]:
    """Collect live non-expired WASAPI render sessions across all active output endpoints.

    Must be called while COM is initialized on the current thread; returned callables
    hold COM interface references and must only be used before COM is uninitialized.
    """
    out: list[dict] = []
    enum = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, comtypes.CLSCTX_ALL)
    # eRender = 0, DEVICE_STATE_ACTIVE = 0x00000001
    devices = enum.EnumAudioEndpoints(0, 1)
    dev_count = int(devices.GetCount())
    for d_idx in range(dev_count):
        try:
            dev = devices.Item(d_idx)
            try:
                dev_id = str(dev.GetId() or f"dev:{d_idx}")
            except Exception:
                dev_id = f"dev:{d_idx}"
            mgr_ptr = dev.Activate(ctypes.byref(IID_IAudioSessionManager2), comtypes.CLSCTX_ALL, None)
            mgr = ctypes.cast(mgr_ptr, ctypes.POINTER(IAudioSessionManager2))
            sess_enum = mgr.GetSessionEnumerator()
            s_count = int(sess_enum.GetCount())
        except Exception:
            continue

        for s_idx in range(s_count):
            try:
                ctrl = sess_enum.GetSession(s_idx)
                # 0 = Inactive, 1 = Active, 2 = Expired. Include Active & Inactive so paused/quiet apps
                # (e.g. Discord when nobody is talking) are muted and reliably restored too.
                if int(ctrl.GetState()) == 2:
                    continue
                ctrl2 = ctrl.QueryInterface(IAudioSessionControl2)
                vol = ctrl.QueryInterface(ISimpleAudioVolume)
                try:
                    pid = int(ctrl2.GetProcessId())
                except Exception:
                    pid = 0
                sess_id = ""
                try:
                    sess_id = str(ctrl2.GetSessionInstanceIdentifier() or "")
                except Exception:
                    pass
                if not sess_id:
                    try:
                        sess_id = str(ctrl2.GetSessionIdentifier() or "")
                    except Exception:
                        pass
                if not sess_id:
                    sess_id = f"pid:{pid}:idx:{s_idx}"
                key = f"{dev_id}|{sess_id}"
                out.append(
                    {
                        "key": key,
                        "pid": pid,
                        "get_mute": lambda v=vol: bool(int(v.GetMute())),
                        "set_mute": lambda muted, v=vol: v.SetMute(1 if muted else 0, None),
                        "get_volume": lambda v=vol: max(0.0, min(1.0, float(v.GetMasterVolume()))),
                        "set_volume": lambda level, v=vol: v.SetMasterVolume(
                            max(0.0, min(1.0, float(level))), None
                        ),
                    }
                )
            except Exception:
                continue
    return out


class BackgroundAudioController:
    """Manual background-app mute/duck controller using Windows WASAPI ISimpleAudioVolume.

    - Skips ClipMic's own process (self_pid / os.getpid()).
    - Includes Windows System Sounds (pid == 0).
    - Records each touched session's baseline (was_muted=False, original_volume) by
      (device_id | session_instance_id) so already-muted apps are never unmuted.
    - level_percent == 0 uses true SetMute(True); 1..99 scales each app's volume
      relatively (original_volume * level_percent / 100.0).
    - Writes a small crash-recovery JSON while active and removes it on restore().
    """

    def __init__(
        self,
        *,
        level_percent: int = 0,
        recovery_path: Optional[Path] = None,
        session_provider: Optional[Callable[[], list[dict]]] = None,
        self_pid: Optional[int] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._active: bool = False
        self._level_percent: int = self._clamp_percent(level_percent)
        self._recovery_path: Optional[Path] = Path(recovery_path) if recovery_path is not None else None
        self._session_provider = session_provider
        self._self_pid: int = int(os.getpid() if self_pid is None else self_pid)
        # key -> {"was_muted": bool, "original_volume": float}
        self._touched: dict[str, dict[str, object]] = {}

    @staticmethod
    def _clamp_percent(value: object) -> int:
        try:
            pct = int(round(float(value)))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0
        return max(0, min(99, pct))

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def level_percent(self) -> int:
        with self._lock:
            return self._level_percent

    def _run_with_sessions(self, fn: Callable[[list[dict]], None]) -> None:
        if self._session_provider is not None:
            fn(list(self._session_provider()))
            return
        coinit = False
        sessions: list[dict] = []
        try:
            try:
                comtypes.CoInitialize()
                coinit = True
            except OSError:
                pass
            sessions = _collect_render_audio_sessions()
            fn(sessions)
        except Exception as exc:
            _log.warning("BackgroundAudioController COM pass failed: %s", exc)
        finally:
            sessions.clear()
            del sessions
            if coinit:
                try:
                    comtypes.CoUninitialize()
                except Exception:
                    pass

    def _write_recovery_file(self) -> None:
        if self._recovery_path is None:
            return
        if not self._touched:
            self._remove_recovery_file()
            return
        try:
            self._recovery_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "sessions": self._touched,
            }
            tmp = self._recovery_path.with_suffix(self._recovery_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self._recovery_path)
        except Exception as exc:
            _log.warning("Failed to write background-mute recovery file: %s", exc)

    def _remove_recovery_file(self) -> None:
        if self._recovery_path is None:
            return
        try:
            self._recovery_path.unlink(missing_ok=True)
        except Exception:
            pass

    @staticmethod
    def _apply_level_to_session(sess: dict, original_volume: float, pct: int) -> None:
        if pct <= 0:
            # Full mute: mute first, and ensure volume is back at original baseline
            # in case we switched from ducking (e.g. 15%) -> 0%.
            sess["set_mute"](True)
            try:
                cur_vol = float(sess["get_volume"]())
                if abs(cur_vol - original_volume) > 0.005:
                    sess["set_volume"](original_volume)
            except Exception:
                pass
        else:
            # Relative ducking: lower volume BEFORE unmuting to avoid any audio pop.
            target_vol = max(0.0, min(1.0, original_volume * (pct / 100.0)))
            sess["set_volume"](target_vol)
            sess["set_mute"](False)

    def _apply_to_sessions_locked(self, sessions: list[dict], *, reapply_existing: bool) -> int:
        pct = self._level_percent
        touched_now = 0
        for sess in sessions:
            try:
                pid = int(sess.get("pid", 0))
                if pid == self._self_pid:
                    continue
                key = str(sess.get("key", ""))
                if not key:
                    continue
                existing = self._touched.get(key)
                if existing is not None:
                    if reapply_existing:
                        self._apply_level_to_session(sess, float(existing["original_volume"]), pct)
                        touched_now += 1
                    continue
                # Never touch sessions that the user already muted themselves.
                if bool(sess["get_mute"]()):
                    continue
                orig_vol = max(0.0, min(1.0, float(sess["get_volume"]())))
                self._touched[key] = {
                    "was_muted": False,
                    "original_volume": orig_vol,
                }
                self._apply_level_to_session(sess, orig_vol, pct)
                touched_now += 1
            except Exception:
                continue
        return touched_now

    def enable(self, level_percent: Optional[int] = None) -> bool:
        """Activate background mute/ducking for all other audio sessions."""
        with self._lock:
            if level_percent is not None:
                self._level_percent = self._clamp_percent(level_percent)
            self._active = True
            self._run_with_sessions(lambda sessions: self._apply_to_sessions_locked(sessions, reapply_existing=True))
            self._write_recovery_file()
            return self._active

    def set_level_percent(self, level_percent: int) -> int:
        """Update mute/duck percentage (0 = full mute, 1..99 = duck %). Applies live if active."""
        with self._lock:
            pct = self._clamp_percent(level_percent)
            changed = pct != self._level_percent
            self._level_percent = pct
            if self._active and changed:
                self._run_with_sessions(
                    lambda sessions: self._apply_to_sessions_locked(sessions, reapply_existing=True)
                )
                self._write_recovery_file()
            return pct

    def refresh(self) -> int:
        """Catch any newly created audio sessions (e.g. newly launched game/call) while active."""
        with self._lock:
            if not self._active:
                return 0
            count_box = [0]

            def _do(sessions: list[dict]) -> None:
                count_box[0] = self._apply_to_sessions_locked(sessions, reapply_existing=False)

            self._run_with_sessions(_do)
            if count_box[0] > 0:
                self._write_recovery_file()
            return count_box[0]

    def _restore_snapshot(self, snapshot: dict[str, dict[str, object]]) -> int:
        if not snapshot:
            return 0
        restored_box = [0]

        def _do(sessions: list[dict]) -> None:
            for sess in sessions:
                try:
                    pid = int(sess.get("pid", 0))
                    if pid == self._self_pid:
                        continue
                    key = str(sess.get("key", ""))
                    entry = snapshot.get(key)
                    if entry is None:
                        continue
                    if bool(entry.get("was_muted", False)):
                        continue
                    orig_vol = max(0.0, min(1.0, float(entry.get("original_volume", 1.0))))
                    sess["set_volume"](orig_vol)
                    sess["set_mute"](False)
                    restored_box[0] += 1
                except Exception:
                    continue

        self._run_with_sessions(_do)
        return restored_box[0]

    def restore(self) -> int:
        """Restore all sessions modified by this controller back to their original state. Idempotent."""
        with self._lock:
            snapshot = dict(self._touched)
            was_active = self._active
            self._active = False
            self._touched.clear()
            restored = 0
            if snapshot:
                restored = self._restore_snapshot(snapshot)
            if was_active or snapshot:
                self._remove_recovery_file()
            return restored

    def toggle(self, level_percent: Optional[int] = None) -> bool:
        """Toggle background mute/ducking ON/OFF and return the new active state."""
        with self._lock:
            if self._active:
                self.restore()
                return False
            return self.enable(level_percent)

    def recover_if_needed(self) -> int:
        """On startup, restore any sessions left muted by a previous hard crash / Task Manager kill."""
        with self._lock:
            if self._recovery_path is None or not self._recovery_path.is_file():
                return 0
            restored = 0
            try:
                raw = json.loads(self._recovery_path.read_text(encoding="utf-8"))
                sessions_map = raw.get("sessions") if isinstance(raw, dict) else None
                if isinstance(sessions_map, dict) and sessions_map:
                    restored = self._restore_snapshot(sessions_map)
                    _log.info("Recovered %d background audio session(s) from previous crash snapshot.", restored)
            except Exception as exc:
                _log.warning("Failed to process background-mute recovery file: %s", exc)
            finally:
                self._remove_recovery_file()
            return restored


def list_loopback_devices() -> list[str]:
    """List available Windows WASAPI loopback playback device names."""
    pyaudio = _import_pyaudio()
    pa = pyaudio.PyAudio()
    try:
        return [str(d["name"]) for d in pa.get_loopback_device_info_generator()]
    except Exception:
        return []
    finally:
        try:
            pa.terminate()
        except Exception:
            pass


def _downmix_to_stereo(
    frames: np.ndarray,
    scratch: Optional[np.ndarray] = None,
    fscratch: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Downmix N-channel int16 frames (N > 2, e.g. 5.1/7.1) into stereo int16 with zero steady-state allocs."""
    n, ch = frames.shape
    if scratch is not None and scratch.shape[0] >= n and scratch.shape[1] == 2:
        out = scratch[:n]
    else:
        out = np.empty((n, 2), dtype=np.int16)

    if fscratch is not None and fscratch.shape[0] >= n and fscratch.shape[1] >= 3:
        left = fscratch[:n, 0]
        right = fscratch[:n, 1]
        tmp = fscratch[:n, 2]
    else:
        left = np.empty(n, dtype=np.float32)
        right = np.empty(n, dtype=np.float32)
        tmp = np.empty(n, dtype=np.float32)

    if ch >= 6:
        # Standard Windows surround order: FL(0), FR(1), FC(2), LFE(3), BL(4), BR(5), [SL(6), SR(7)]
        np.copyto(left, frames[:, 0], casting="unsafe")
        np.copyto(right, frames[:, 1], casting="unsafe")
        np.multiply(frames[:, 2], np.float32(0.707), out=tmp, casting="unsafe")
        np.add(left, tmp, out=left)
        np.add(right, tmp, out=right)
        np.multiply(frames[:, 4], np.float32(0.5), out=tmp, casting="unsafe")
        np.add(left, tmp, out=left)
        np.multiply(frames[:, 5], np.float32(0.5), out=tmp, casting="unsafe")
        np.add(right, tmp, out=right)
        if ch >= 8:
            np.multiply(frames[:, 6], np.float32(0.5), out=tmp, casting="unsafe")
            np.add(left, tmp, out=left)
            np.multiply(frames[:, 7], np.float32(0.5), out=tmp, casting="unsafe")
            np.add(right, tmp, out=right)
    else:
        # Quad / 3ch / 5ch fallback: average even channels -> L, odd channels -> R
        left.fill(0.0)
        right.fill(0.0)
        l_cnt = 0
        r_cnt = 0
        for c in range(ch):
            if c % 2 == 0:
                np.add(left, frames[:, c], out=left, casting="unsafe")
                l_cnt += 1
            else:
                np.add(right, frames[:, c], out=right, casting="unsafe")
                r_cnt += 1
        if l_cnt > 1:
            left *= 1.0 / l_cnt
        if r_cnt > 1:
            right *= 1.0 / r_cnt

    np.clip(left, -32768.0, 32767.0, out=left)
    np.clip(right, -32768.0, 32767.0, out=right)
    np.copyto(out[:, 0], left, casting="unsafe")
    np.copyto(out[:, 1], right, casting="unsafe")
    return out


class LoopbackRingBuffer:
    """Continuously captures the last N seconds of Windows WASAPI loopback audio in RAM.

    Handles mono, stereo, and multi-channel (5.1/7.1) endpoints, plus automatic recovery
    on USB/Bluetooth hot-swap, default playback device changes, and sleep/wake resume.
    """

    def __init__(
        self,
        duration_s: float = 30.0,
        chunk_frames: int = 1024,
        on_status_change: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.duration_s = float(duration_s)
        self.chunk_frames = int(chunk_frames)
        self._on_status_change = on_status_change

        self._lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self._pa: Optional[object] = None
        self._pa_continue: int = 0
        self._stream = None
        self._running = False
        self._stop_event = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None

        self.state: str = "stopped"  # "stopped" | "active" | "reconnecting" | "error"
        self.last_error: str = ""
        self.sample_rate: int = 48000
        self.channels: int = 2
        self._stream_channels: int = 2
        self.device_name: str = ""
        self.target_device: Optional[str] = None
        self._active_render_id: Optional[str] = None
        self.include_discord: bool = True
        self.active_apps: list[str] = []
        self._discord_only: bool = False

        self._capacity: int = 0
        self._buf: np.ndarray = np.zeros((0, 2), dtype=np.int16)
        scratch_len = max(4096, self.chunk_frames * 4)
        self._downmix_scratch: np.ndarray = np.empty((scratch_len, 2), dtype=np.int16)
        self._downmix_fscratch: np.ndarray = np.empty((scratch_len, 3), dtype=np.float32)
        self._write_pos: int = 0
        self._filled: int = 0
        self._last_callback_ts: float = 0.0
        self._last_callback_qpc: int = 0
        self._last_signal_ts: float = 0.0

    def set_status_callback(self, cb: Optional[Callable[[str, str], None]]) -> None:
        self._on_status_change = cb

    def _set_state(self, state: str, detail: str = "") -> None:
        changed = (state != self.state) or (detail != self.last_error)
        self.state = state
        self.last_error = detail
        if changed and self._on_status_change is not None:
            try:
                self._on_status_change(state, detail)
            except Exception:
                pass

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_reconnecting(self) -> bool:
        return self.state == "reconnecting"

    def set_include_discord(self, enabled: bool) -> None:
        self.include_discord = bool(enabled)

    def refresh_active_sessions(self) -> list[str]:
        """Query active playback apps (called from UI timer, never on audio thread)."""
        apps = get_active_audio_sessions()
        self.active_apps = apps
        self._discord_only = bool(apps) and all(a.lower() == "discord" for a in apps)
        return apps

    def is_receiving_audio(self) -> bool:
        return self._running and (time.monotonic() - self._last_signal_ts) < 1.8

    def _find_loopback_device(self, pa) -> dict:
        pyaudio = _import_pyaudio()
        if self.target_device:
            for loopback in pa.get_loopback_device_info_generator():
                if str(loopback["name"]) == self.target_device:
                    return loopback

        if hasattr(pa, "get_default_wasapi_loopback"):
            try:
                dev = pa.get_default_wasapi_loopback()
                if dev:
                    return dev
            except Exception:
                pass

        wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_out = pa.get_device_info_by_index(int(wasapi_info["defaultOutputDevice"]))
        if default_out.get("isLoopbackDevice"):
            return default_out

        for loopback in pa.get_loopback_device_info_generator():
            if default_out["name"] in loopback["name"]:
                return loopback

        raise RuntimeError("No Windows WASAPI loopback playback device found.")

    def _close_stream_only(self) -> None:
        """Tear down PortAudio stream and instance without stopping the watchdog."""
        self._running = False
        stream = self._stream
        pa = self._pa
        self._stream = None
        self._pa = None

        if stream is not None:
            try:
                if stream.is_active():
                    stream.stop_stream()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass

    def _open_stream(self) -> None:
        pyaudio = _import_pyaudio()
        self._pa_continue = int(pyaudio.paContinue)
        pa = pyaudio.PyAudio()
        try:
            dev = self._find_loopback_device(pa)
            rate = int(round(float(dev.get("defaultSampleRate") or 48000)))
            if rate <= 0:
                rate = 48000
            native_ch = max(1, int(dev.get("maxInputChannels") or 2))
            buf_ch = 1 if native_ch == 1 else 2
            capacity = max(1, int(round(rate * self.duration_s)))

            # Try native channel count first (required for 5.1/7.1 WASAPI loopback), then fallbacks
            chan_candidates: list[int] = [native_ch]
            for fallback_ch in (2, 1):
                if fallback_ch not in chan_candidates:
                    chan_candidates.append(fallback_ch)

            stream = None
            opened_ch = native_ch
            last_exc: Optional[Exception] = None
            for try_ch in chan_candidates:
                try:
                    stream = pa.open(
                        format=pyaudio.paInt16,
                        channels=try_ch,
                        rate=rate,
                        frames_per_buffer=self.chunk_frames,
                        input=True,
                        input_device_index=int(dev["index"]),
                        stream_callback=self._on_audio,
                        start=False,
                    )
                    opened_ch = try_ch
                    break
                except Exception as exc:
                    last_exc = exc

            if stream is None:
                raise last_exc or RuntimeError("Failed to open WASAPI loopback stream.")

            buf_ch = 1 if opened_ch == 1 else 2
            with self._lock:
                self._pa = pa
                self.sample_rate = rate
                self.channels = buf_ch
                self._stream_channels = opened_ch
                self.device_name = str(dev["name"])
                # Reallocate only if shape changed (pre-allocated fixed memory during steady state)
                if self._buf.shape != (capacity, buf_ch):
                    self._buf = np.zeros((capacity, buf_ch), dtype=np.int16)
                else:
                    self._buf.fill(0)
                self._capacity = capacity
                self._write_pos = 0
                self._filled = 0
                self._last_callback_ts = time.monotonic()
                self._last_callback_qpc = _query_qpc()

            self._stream = stream
            self._active_render_id = get_default_render_device_id() if self.target_device is None else None
            self._running = True
            self._stream.start_stream()
            self._set_state("active", "")
            _log.info(
                "WASAPI loopback started: %s (%d Hz, %dch -> %dch buffer)",
                self.device_name,
                rate,
                opened_ch,
                buf_ch,
            )
        except Exception:
            try:
                pa.terminate()
            except Exception:
                pass
            self._pa = None
            self._stream = None
            self._running = False
            raise

    def _ensure_watchdog(self) -> None:
        if self._watchdog_thread and self._watchdog_thread.is_alive():
            return
        self._stop_event.clear()
        t = threading.Thread(target=self._watchdog_loop, name="ClipMic-AudioWatchdog", daemon=True)
        self._watchdog_thread = t
        t.start()

    def _needs_reconnect(self, last_wall: float, last_mono: float) -> tuple[bool, str]:
        now_wall = time.time()
        now_mono = time.monotonic()
        # Sleep/wake resume detection (wall clock jumped significantly relative to monotonic or vice versa)
        drift = abs((now_wall - last_wall) - (now_mono - last_mono))
        if drift > 4.0:
            return True, "system wake from sleep"

        if not self._running or self._stream is None:
            return True, "stream inactive"

        try:
            if not self._stream.is_active():
                return True, "device disconnected or stream stopped"
        except Exception:
            return True, "stream handle error"

        if self.target_device is None:
            cur_id = get_default_render_device_id()
            if cur_id and self._active_render_id and cur_id != self._active_render_id:
                return True, "default playback device changed"

        return False, ""

    def _watchdog_loop(self) -> None:
        backoff = 1.0
        last_wall = time.time()
        last_mono = time.monotonic()
        while not self._stop_event.is_set():
            wait_s = 1.5 if self.state == "active" else backoff
            if self._stop_event.wait(wait_s):
                break

            with self._ctrl_lock:
                if self._stop_event.is_set():
                    break
                need, reason = self._needs_reconnect(last_wall, last_mono)
                last_wall = time.time()
                last_mono = time.monotonic()
                if not need:
                    backoff = 1.0
                    continue

                _log.warning("WASAPI loopback reconnect triggered (%s)", reason)
                self._set_state("reconnecting", reason)
                self._close_stream_only()
                try:
                    self._open_stream()
                    backoff = 1.0
                except Exception as exc:
                    _log.warning("WASAPI loopback reconnect failed (retry in %.1fs): %s", backoff, exc)
                    self._set_state("reconnecting", str(exc))
                    backoff = min(10.0, backoff * 2.0)

    def start(self, target_device: Optional[str] = None, *, auto_reconnect: bool = True) -> None:
        with self._ctrl_lock:
            if target_device is not None:
                self.target_device = target_device or None
            if self._running:
                if auto_reconnect:
                    self._ensure_watchdog()
                return
            self._stop_event.clear()
            try:
                self._open_stream()
            except Exception as exc:
                self._set_state("reconnecting" if auto_reconnect else "error", str(exc))
                if auto_reconnect:
                    self._ensure_watchdog()
                raise
            if auto_reconnect:
                self._ensure_watchdog()

    def restart(self, target_device: Optional[str] = None) -> None:
        with self._ctrl_lock:
            self._close_stream_only()
            self.target_device = target_device or None
            try:
                self._open_stream()
            except Exception as exc:
                self._set_state("reconnecting", str(exc))
                self._ensure_watchdog()
                raise
            self._ensure_watchdog()

    def stop(self) -> None:
        self._stop_event.set()
        wd = self._watchdog_thread
        if wd is not None and wd is not threading.current_thread() and wd.is_alive():
            wd.join(timeout=0.4)
        self._watchdog_thread = None
        with self._ctrl_lock:
            self._close_stream_only()
            self._set_state("stopped", "")

    def _write_silence_locked(self, count: int) -> None:
        """Write `count` frames of zero silence into the ring buffer (caller holds self._lock)."""
        cap = self._capacity
        if count <= 0 or cap <= 0:
            return
        if count >= cap:
            self._buf.fill(0)
            self._write_pos = 0
            self._filled = cap
            return
        end = self._write_pos + count
        if end <= cap:
            self._buf[self._write_pos:end].fill(0)
        else:
            first = cap - self._write_pos
            self._buf[self._write_pos:].fill(0)
            self._buf[:count - first].fill(0)
        self._write_pos = end % cap
        self._filled = min(cap, self._filled + count)

    def _on_audio(self, in_data, frame_count: int, time_info, status_flags):
        pa_continue = self._pa_continue
        if not self._running or not in_data:
            return (None, pa_continue)

        raw = np.frombuffer(in_data, dtype=np.int16)
        in_ch = self._stream_channels
        usable = (len(raw) // in_ch) * in_ch
        if usable == 0:
            return (None, pa_continue)
        frames = raw[:usable].reshape(-1, in_ch)
        if in_ch > 2:
            frames = _downmix_to_stereo(frames, self._downmix_scratch, self._downmix_fscratch)

        # If Discord listening is toggled OFF and Discord is the only active app, skip buffering
        if not self.include_discord and self._discord_only:
            return (None, pa_continue)

        # Peak check without allocating an abs copy of the full array
        if int(frames.max()) > 40 or int(frames.min()) < -40:
            self._last_signal_ts = time.monotonic()

        n = len(frames)
        now_qpc = _query_qpc()
        freq = _query_qpc_freq()
        with self._lock:
            cap = self._capacity
            if cap <= 0 or frames.shape[1] != self._buf.shape[1]:
                return (None, pa_continue)
            # Pad any silence pause (e.g. silent loading screen) so timeline stays locked to per-app QPC
            if self._last_callback_qpc > 0 and now_qpc > self._last_callback_qpc and self.sample_rate > 0:
                dt_s = (now_qpc - self._last_callback_qpc) / float(freq)
                if dt_s > 0.08:
                    gap_frames = int(round(dt_s * self.sample_rate)) - n
                    if gap_frames > int(0.05 * self.sample_rate):
                        self._write_silence_locked(min(cap, gap_frames))
            if n >= cap:
                self._buf[:] = frames[-cap:]
                self._write_pos = 0
                self._filled = cap
            else:
                end = self._write_pos + n
                if end <= cap:
                    self._buf[self._write_pos:end] = frames
                else:
                    first = cap - self._write_pos
                    self._buf[self._write_pos:] = frames[:first]
                    self._buf[:n - first] = frames[first:]
                self._write_pos = end % cap
                self._filled = min(cap, self._filled + n)
            self._last_callback_ts = time.monotonic()
            self._last_callback_qpc = now_qpc

        return (None, pa_continue)

    def set_duration(self, duration_s: float) -> None:
        """Resize the loopback ring buffer in place without restarting the audio stream."""
        dur = max(1.0, min(180.0, float(duration_s)))
        with self._lock:
            self.duration_s = dur
            rate = self.sample_rate if self.sample_rate > 0 else CAPTURE_SAMPLE_RATE
            ch = self.channels if self.channels > 0 else 2
            new_cap = max(1, int(round(rate * dur)))
            if self._capacity == new_cap and self._buf.shape == (new_cap, ch):
                return
            if self._buf.shape[0] > 0 and self._capacity > 0:
                if self._filled == 0:
                    recent = np.zeros((0, ch), dtype=np.int16)
                elif self._filled < self._capacity:
                    recent = self._buf[:self._filled]
                else:
                    pos = self._write_pos
                    recent = np.concatenate((self._buf[pos:], self._buf[:pos]), axis=0)
                keep = min(len(recent), new_cap)
                new_buf = np.zeros((new_cap, ch), dtype=np.int16)
                if keep > 0:
                    new_buf[:keep] = recent[-keep:]
                self._buf = new_buf
                self._capacity = new_cap
                self._filled = keep
                self._write_pos = keep if keep < new_cap else 0
            else:
                self._capacity = new_cap

    def snapshot(self) -> tuple[np.ndarray, int]:
        """Return a chronological copy of the buffered audio (int16 frames, sample_rate)."""
        data, sr, _qpc, _freq = self.snapshot_with_qpc()
        return data, sr

    def snapshot_with_qpc(self) -> tuple[np.ndarray, int, int, int]:
        """Return a chronological copy of buffered audio plus end QPC timestamp and frequency."""
        freq = _query_qpc_freq()
        now_qpc = _query_qpc()
        with self._lock:
            if self._filled == 0:
                return np.zeros((0, self.channels), dtype=np.int16), self.sample_rate, now_qpc, freq
            if self._filled < self._capacity:
                data = self._buf[:self._filled].copy()
            else:
                pos = self._write_pos
                data = np.concatenate((self._buf[pos:], self._buf[:pos]), axis=0)
            end_qpc = self._last_callback_qpc or now_qpc
            cap = self._capacity
            sr = self.sample_rate
            ch = self.channels
        # Pad tail silence up to wall-clock now so snapshot aligns with per-app procloop
        if end_qpc > 0 and now_qpc > end_qpc and sr > 0 and cap > 0:
            dt_s = (now_qpc - end_qpc) / float(freq)
            if dt_s > 0.03:
                tail_frames = min(cap, int(round(dt_s * sr)))
                if tail_frames > 0:
                    if tail_frames >= cap:
                        data = np.zeros((cap, ch), dtype=np.int16)
                    else:
                        pad = np.zeros((tail_frames, ch), dtype=np.int16)
                        data = np.concatenate((data, pad), axis=0)[-cap:]
                    end_qpc = now_qpc
        return data, sr, end_qpc, freq

    def buffered_seconds(self) -> float:
        with self._lock:
            if self.sample_rate <= 0:
                return 0.0
            return self._filled / float(self.sample_rate)


# ---------------------------------------------------------------------------
# Multi-Channel Per-App Process Loopback + Microphone 30s Capture Engine
# ---------------------------------------------------------------------------

CAPTURE_SAMPLE_RATE = 48000
CAPTURE_CHANNELS = 2
_IDLE_RELEASE_S = 60.0
_SCAN_INTERVAL_S = 2.2

_NON_GAME_EXES: set[str] = {
    "chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "arc", "waterfox",
    "discord", "discordptb", "discordcanary", "teams", "ms-teams", "slack", "zoom",
    "telegram", "whatsapp", "skype", "ts3client_win64", "mumble",
    "spotify", "vlc", "wmplayer", "foobar2000", "itunes", "musicbee", "audacity",
    "obs64", "obs32", "streamlabs obs", "voicemeeter", "voicemeeterpro",
    "voicemeeter8", "voicemeeter8x64", "steelseriesgg", "steelseriessonar",
    "nvidia overlay", "nvcontainer", "nvidia broadcast", "nvidia share", "nvbroadcast",
    "clipmic", "medal", "medalencoder", "rtss", "msiafterburner",
    "explorer", "shellexperiencehost", "applicationframehost", "searchhost",
    "python", "pythonw", "powershell", "pwsh", "cmd", "windowsterminal",
    "code", "devenv", "steamwebhelper", "steam", "epicgameslauncher", "riotclientservices",
}

_KNOWN_GAME_EXES: set[str] = {
    "overwatch",
    "valorant",
    "valorant-win64-shipping",
    "fortniteclient-win64-shipping",
    "cs2",
    "csgo",
    "r5apex",
    "league of legends",
    "rocketleague",
    "cod",
    "rainbowsix",
    "destiny2",
    "dota2",
    "eldenring",
    "marvel-win64-shipping",
    "pubg",
    "tslgame",
    "deadlock",
    "helldivers2",
    "rustclient",
    "escapefromtarkov",
    "bf2042",
    "halo_infinite",
}

_GAME_PATH_MARKERS: tuple[str, ...] = (
    "\\steamapps\\",
    "\\epic games\\",
    "\\riot games\\",
    "\\xboxgames\\",
    "\\ea games\\",
    "\\origin games\\",
    "\\ubisoft game launcher\\games\\",
    "\\gog galaxy\\games\\",
    "\\battle.net\\",
    "\\rockstar games\\",
    "\\blizzard\\",
    "\\games\\",
)

_GAME_DLL_MARKERS: tuple[str, ...] = (
    "d3d12.dll",
    "vulkan-1.dll",
    "steam_api64.dll",
    "steam_api.dll",
    "xinput1_4.dll",
    "xinput1_3.dll",
    "eossdk-win64-shipping.dll",
)

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32 = ctypes.WinDLL("user32", use_last_error=True)


def _query_qpc() -> int:
    val = ctypes.c_int64(0)
    _kernel32.QueryPerformanceCounter(ctypes.byref(val))
    return int(val.value)


def _query_qpc_freq() -> int:
    val = ctypes.c_int64(0)
    _kernel32.QueryPerformanceFrequency(ctypes.byref(val))
    return int(val.value) if val.value > 0 else 10_000_000


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("rcMonitor", _RECT),
        ("rcWork", _RECT),
        ("dwFlags", ctypes.c_uint32),
    ]


def _get_foreground_fullscreen_pid() -> Optional[int]:
    """Return the PID owning the foreground window if it fills its monitor (fullscreen/borderless)."""
    try:
        hwnd = _user32.GetForegroundWindow()
        if not hwnd:
            return None
        pid = ctypes.c_uint32(0)
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value <= 0:
            return None
        wr = _RECT()
        if not _user32.GetWindowRect(hwnd, ctypes.byref(wr)):
            return None
        mon = _user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        if not mon:
            return None
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not _user32.GetMonitorInfoW(mon, ctypes.byref(mi)):
            return None
        mr = mi.rcMonitor
        win_w = wr.right - wr.left
        win_h = wr.bottom - wr.top
        mon_w = mr.right - mr.left
        mon_h = mr.bottom - mr.top
        if mon_w <= 0 or mon_h <= 0:
            return None
        # Covers fullscreen and borderless fullscreen (within 8px tolerance)
        if win_w >= mon_w - 8 and win_h >= mon_h - 8:
            return int(pid.value)
    except Exception:
        pass
    return None


def _has_game_gpu_module(pid: int) -> bool:
    """Best-effort check for 3D game/SDK DLLs in a process (safe against anti-cheat AccessDenied)."""
    try:
        proc = psutil.Process(pid)
        for mm in proc.memory_maps():
            p = (mm.path or "").lower()
            if p.endswith(_GAME_DLL_MARKERS):
                return True
    except Exception:
        return False
    return False


def detect_channel_kind(
    exe_name: str,
    exe_path: str = "",
    pids: Optional[list[int]] = None,
    *,
    foreground_fs_pid: Optional[int] = None,
    check_modules: bool = True,
    proc_cache: Optional[_ProcessMetaCache] = None,
) -> str:
    """Classify a process channel as 'game' or 'app'."""
    stem = exe_name[:-4].lower() if exe_name.lower().endswith(".exe") else exe_name.lower()
    if not stem and exe_path:
        stem = Path(exe_path).stem.lower()
    if stem in _NON_GAME_EXES:
        return "app"
    if stem in _KNOWN_GAME_EXES:
        return "game"

    low_path = (exe_path or "").lower()
    if any(marker in low_path for marker in _GAME_PATH_MARKERS):
        return "game"
    if stem.endswith(("-win64-shipping", "-wingdk-shipping", "_win64_shipping")):
        return "game"

    pid_set = set(pids or [])
    if foreground_fs_pid is not None and foreground_fs_pid in pid_set:
        return "game"

    if check_modules and pids:
        cache = proc_cache if proc_cache is not None else _DEFAULT_PROC_CACHE
        for p in pids[:2]:
            if cache.has_game_gpu_module(p):
                return "game"

    return "app"


class _ProcLoopLib:
    """Thin ctypes wrapper over native/procloopback/clipmic_procloop.dll."""

    def __init__(self, dll_path: Optional[Path] = None) -> None:
        self._path = dll_path or paths.procloop_dll_path()
        self._dll = None
        self._supported: Optional[bool] = None
        self.last_probe_hr: int = 0

    def _load(self):
        if self._dll is not None:
            return self._dll
        if not self._path.is_file():
            return None
        try:
            dll = ctypes.CDLL(str(self._path))
            dll.procloop_is_supported.argtypes = [ctypes.POINTER(ctypes.c_int32)]
            dll.procloop_is_supported.restype = ctypes.c_int
            dll.procloop_create.argtypes = [ctypes.c_uint32, ctypes.c_double, ctypes.POINTER(ctypes.c_int32)]
            dll.procloop_create.restype = ctypes.c_void_p
            dll.procloop_snapshot.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
            ]
            dll.procloop_snapshot.restype = ctypes.c_uint32
            dll.procloop_ms_since_signal.argtypes = [ctypes.c_void_p]
            dll.procloop_ms_since_signal.restype = ctypes.c_int64
            dll.procloop_is_running.argtypes = [ctypes.c_void_p]
            dll.procloop_is_running.restype = ctypes.c_int
            dll.procloop_last_error.argtypes = [ctypes.c_void_p]
            dll.procloop_last_error.restype = ctypes.c_int32
            if hasattr(dll, "procloop_resize"):
                dll.procloop_resize.argtypes = [ctypes.c_void_p, ctypes.c_double]
                dll.procloop_resize.restype = ctypes.c_int
            if hasattr(dll, "procloop_capacity_frames"):
                dll.procloop_capacity_frames.argtypes = [ctypes.c_void_p]
                dll.procloop_capacity_frames.restype = ctypes.c_uint32
            if hasattr(dll, "procloop_create_device"):
                dll.procloop_create_device.argtypes = [
                    ctypes.c_wchar_p,
                    ctypes.c_uint32,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_int32),
                ]
                dll.procloop_create_device.restype = ctypes.c_void_p
            if hasattr(dll, "procloop_create_mic"):
                dll.procloop_create_mic.argtypes = [
                    ctypes.c_wchar_p,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_int32),
                ]
                dll.procloop_create_mic.restype = ctypes.c_void_p
            if hasattr(dll, "rendertap_create"):
                dll.rendertap_create.argtypes = [ctypes.c_double]
                dll.rendertap_create.restype = ctypes.c_void_p
                dll.rendertap_resize.argtypes = [ctypes.c_void_p, ctypes.c_double]
                dll.rendertap_resize.restype = ctypes.c_int
                dll.rendertap_active_mask.argtypes = [ctypes.c_void_p]
                dll.rendertap_active_mask.restype = ctypes.c_uint32
                dll.rendertap_snapshot_slot.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_int64),
                    ctypes.POINTER(ctypes.c_int64),
                    ctypes.POINTER(ctypes.c_int64),
                ]
                dll.rendertap_snapshot_slot.restype = ctypes.c_uint32
                dll.rendertap_destroy.argtypes = [ctypes.c_void_p]
                dll.rendertap_destroy.restype = None
            dll.procloop_destroy.argtypes = [ctypes.c_void_p]
            dll.procloop_destroy.restype = None
            self._dll = dll
            return dll
        except Exception as exc:
            _log.warning("Could not load %s: %s", self._path, exc)
            return None

    def is_supported(self) -> bool:
        if self._supported is not None:
            return self._supported
        dll = self._load()
        if dll is None:
            self._supported = False
            return False
        hr = ctypes.c_int32(0)
        try:
            ok = bool(dll.procloop_is_supported(ctypes.byref(hr)))
            self.last_probe_hr = int(hr.value)
            self._supported = ok
        except Exception as exc:
            _log.warning("procloop_is_supported failed: %s", exc)
            self._supported = False
        return bool(self._supported)

    def create(self, pid: int, duration_s: float) -> tuple[Optional[int], int]:
        dll = self._load()
        if dll is None:
            return None, -1
        hr = ctypes.c_int32(0)
        handle = dll.procloop_create(ctypes.c_uint32(pid), ctypes.c_double(duration_s), ctypes.byref(hr))
        return (int(handle) if handle else None), int(hr.value)

    def has_native_device(self) -> bool:
        dll = self._load()
        return dll is not None and hasattr(dll, "procloop_create_device")

    def create_device(self, endpoint_id: Optional[str], role: int, duration_s: float) -> tuple[Optional[int], int]:
        dll = self._load()
        if dll is None or not hasattr(dll, "procloop_create_device"):
            return None, -1
        hr = ctypes.c_int32(0)
        handle = dll.procloop_create_device(
            endpoint_id or None,
            ctypes.c_uint32(int(role)),
            ctypes.c_double(duration_s),
            ctypes.byref(hr),
        )
        return (int(handle) if handle else None), int(hr.value)

    def has_native_mic(self) -> bool:
        dll = self._load()
        return dll is not None and hasattr(dll, "procloop_create_mic")

    def create_mic(self, endpoint_id: Optional[str], duration_s: float) -> tuple[Optional[int], int]:
        dll = self._load()
        if dll is None or not hasattr(dll, "procloop_create_mic"):
            return None, -1
        hr = ctypes.c_int32(0)
        handle = dll.procloop_create_mic(
            endpoint_id or None,
            ctypes.c_double(duration_s),
            ctypes.byref(hr),
        )
        return (int(handle) if handle else None), int(hr.value)

    def has_rendertap(self) -> bool:
        dll = self._load()
        return dll is not None and hasattr(dll, "rendertap_create")

    def rendertap_create(self, duration_s: float) -> Optional[int]:
        dll = self._load()
        if dll is None or not hasattr(dll, "rendertap_create"):
            return None
        h = dll.rendertap_create(ctypes.c_double(duration_s))
        return int(h) if h else None

    def rendertap_resize(self, handle: int, duration_s: float) -> bool:
        dll = self._load()
        if dll is None or not handle or not hasattr(dll, "rendertap_resize"):
            return False
        return bool(dll.rendertap_resize(ctypes.c_void_p(handle), ctypes.c_double(duration_s)))

    def rendertap_active_mask(self, handle: int) -> int:
        dll = self._load()
        if dll is None or not handle or not hasattr(dll, "rendertap_active_mask"):
            return 0
        return int(dll.rendertap_active_mask(ctypes.c_void_p(handle)))

    def rendertap_snapshot_slot(
        self, handle: int, slot_idx: int, max_frames: int
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        dll = self._load()
        if dll is None or not handle or not hasattr(dll, "rendertap_snapshot_slot"):
            return np.zeros((0, CAPTURE_CHANNELS), dtype=np.float32), 0, CAPTURE_SAMPLE_RATE, _query_qpc(), _query_qpc_freq(), -1
        buf = np.empty((max_frames, CAPTURE_CHANNELS), dtype=np.float32)
        mode = ctypes.c_uint32(0)
        sr = ctypes.c_uint32(CAPTURE_SAMPLE_RATE)
        end_qpc = ctypes.c_int64(0)
        qpc_freq = ctypes.c_int64(_query_qpc_freq())
        ms_sig = ctypes.c_int64(-1)
        n = int(
            dll.rendertap_snapshot_slot(
                ctypes.c_void_p(handle),
                ctypes.c_uint32(int(slot_idx)),
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(max_frames),
                ctypes.byref(mode),
                ctypes.byref(sr),
                ctypes.byref(end_qpc),
                ctypes.byref(qpc_freq),
                ctypes.byref(ms_sig),
            )
        )
        take = min(n, max_frames)
        return (
            buf[:take].copy(),
            int(mode.value),
            int(sr.value) or CAPTURE_SAMPLE_RATE,
            int(end_qpc.value),
            int(qpc_freq.value) or _query_qpc_freq(),
            int(ms_sig.value),
        )

    def rendertap_destroy(self, handle: int) -> None:
        dll = self._load()
        if dll is not None and handle and hasattr(dll, "rendertap_destroy"):
            try:
                dll.rendertap_destroy(ctypes.c_void_p(handle))
            except Exception:
                pass

    def snapshot(self, handle: int, max_frames: int) -> tuple[np.ndarray, int, int, int]:
        dll = self._load()
        if dll is None or not handle:
            return np.zeros((0, CAPTURE_CHANNELS), dtype=np.float32), CAPTURE_SAMPLE_RATE, _query_qpc(), _query_qpc_freq()
        buf = np.empty((max_frames, CAPTURE_CHANNELS), dtype=np.float32)
        sr = ctypes.c_uint32(CAPTURE_SAMPLE_RATE)
        end_qpc = ctypes.c_int64(0)
        qpc_freq = ctypes.c_int64(_query_qpc_freq())
        n = int(
            dll.procloop_snapshot(
                ctypes.c_void_p(handle),
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(max_frames),
                ctypes.byref(sr),
                ctypes.byref(end_qpc),
                ctypes.byref(qpc_freq),
            )
        )
        take = min(n, max_frames)
        return buf[:take].copy(), int(sr.value) or CAPTURE_SAMPLE_RATE, int(end_qpc.value), int(qpc_freq.value) or _query_qpc_freq()

    def ms_since_signal(self, handle: int) -> int:
        dll = self._load()
        if dll is None or not handle:
            return -1
        return int(dll.procloop_ms_since_signal(ctypes.c_void_p(handle)))

    def is_running(self, handle: int) -> bool:
        dll = self._load()
        if dll is None or not handle:
            return False
        return bool(dll.procloop_is_running(ctypes.c_void_p(handle)))

    def resize(self, handle: int, duration_s: float) -> bool:
        dll = self._load()
        if dll is None or not handle or not hasattr(dll, "procloop_resize"):
            return False
        return bool(dll.procloop_resize(ctypes.c_void_p(handle), ctypes.c_double(duration_s)))

    def capacity_frames(self, handle: int) -> int:
        dll = self._load()
        if dll is None or not handle or not hasattr(dll, "procloop_capacity_frames"):
            return 0
        return int(dll.procloop_capacity_frames(ctypes.c_void_p(handle)))

    def destroy(self, handle: int) -> None:
        dll = self._load()
        if dll is not None and handle:
            try:
                dll.procloop_destroy(ctypes.c_void_p(handle))
            except Exception:
                pass


class MicRingBuffer:
    """Lightweight parallel shared-mode WASAPI microphone ring buffer (48 kHz stereo int16 internal, float32 snapshot).

    Never opens exclusive mode so Discord, games, and ClipMic's Direct Mic APO stay unblocked.
    Fails gracefully if no microphone is available or Windows mic permission is denied.
    """

    def __init__(self, duration_s: float = 30.0, *, lib: Optional[_ProcLoopLib] = None) -> None:
        self.duration_s = float(duration_s)
        self.sample_rate = CAPTURE_SAMPLE_RATE
        self.channels = CAPTURE_CHANNELS
        self._capacity = max(CAPTURE_SAMPLE_RATE, int(round(self.duration_s * CAPTURE_SAMPLE_RATE)))
        self._lib: Optional[_ProcLoopLib] = lib
        self._native_handle: Optional[int] = None
        self._lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None
        self._running = False
        self._stop_event = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._active_capture_id: Optional[str] = None
        self._buf: Optional[np.ndarray] = None
        self._f32_scratch: np.ndarray = np.empty((2048, CAPTURE_CHANNELS), dtype=np.float32)
        self._i16_scratch: np.ndarray = np.empty((2048, CAPTURE_CHANNELS), dtype=np.int16)
        self._write_pos = 0
        self._filled = 0
        self._last_write_qpc = 0
        self._last_signal_qpc = 0
        self._src_rate = CAPTURE_SAMPLE_RATE
        self.device_name: Optional[str] = None
        self.last_error: str = ""

    @property
    def is_running(self) -> bool:
        if self._native_handle and self._lib is not None:
            return self._running and self._lib.is_running(self._native_handle)
        return self._running

    @staticmethod
    def _resolve_native_capture_endpoint_id(device_name: Optional[str]) -> Optional[str]:
        if not device_name:
            return None
        try:
            from native.directmic import apo_setup
            low = device_name.lower()
            eps = apo_setup.list_capture_endpoints()
            for ep in eps:
                if ep["name"].lower() == low:
                    return f"{{0.0.1.00000000}}.{ep['guid']}"
            for ep in eps:
                if ep["desc"] and ep["desc"].lower() in low:
                    return f"{{0.0.1.00000000}}.{ep['guid']}"
        except Exception:
            pass
        return None

    def _resolve_input_device(self, target_name: Optional[str]) -> tuple[Optional[int], int, int]:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        wasapi_idx = next((i for i, h in enumerate(hostapis) if "WASAPI" in h.get("name", "").upper()), None)
        chosen_idx: Optional[int] = None
        if target_name:
            low = target_name.lower()
            for idx, d in enumerate(devices):
                if int(d.get("max_input_channels", 0)) <= 0:
                    continue
                if wasapi_idx is not None and d.get("hostapi") != wasapi_idx:
                    continue
                if str(d.get("name", "")).lower() == low:
                    chosen_idx = idx
                    break
        if chosen_idx is None and wasapi_idx is not None:
            def_in = hostapis[wasapi_idx].get("default_input_device")
            if def_in is not None and int(def_in) >= 0:
                chosen_idx = int(def_in)
        if chosen_idx is None:
            def_in = sd.default.device[0] if isinstance(sd.default.device, (tuple, list)) else None
            if def_in is not None and int(def_in) >= 0:
                chosen_idx = int(def_in)
        if chosen_idx is None:
            raise RuntimeError("No microphone input device available.")
        info = devices[chosen_idx]
        max_ch = max(1, min(2, int(info.get("max_input_channels", 1))))
        sr = int(round(float(info.get("default_samplerate") or CAPTURE_SAMPLE_RATE)))
        if sr <= 0:
            sr = CAPTURE_SAMPLE_RATE
        return chosen_idx, max_ch, sr

    def _close_stream_only(self) -> None:
        self._running = False
        nh = self._native_handle
        self._native_handle = None
        if nh and self._lib is not None:
            self._lib.destroy(nh)
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _open_stream(self, device_name: Optional[str]) -> bool:
        self._close_stream_only()
        self.device_name = device_name
        self.last_error = ""
        # Prefer zero-GIL native C++ WASAPI shared-mode mic capture when available
        if self._lib is not None and self._lib.has_native_mic():
            ep_id = self._resolve_native_capture_endpoint_id(device_name)
            if device_name is None or ep_id is not None:
                nh, hr = self._lib.create_mic(ep_id, self.duration_s)
                if nh:
                    self._native_handle = nh
                    self._active_capture_id = get_default_capture_device_id() if device_name is None else ep_id
                    self._running = True
                    _log.info(
                        "Mic %.0fs native WASAPI buffer started (dev=%s, 48000 Hz, 0 GIL callbacks)",
                        self.duration_s,
                        device_name or "Default",
                    )
                    return True
                _log.debug("Native mic capture failed (hr=0x%08X), falling back to sounddevice.", hr & 0xFFFFFFFF)
        try:
            dev_idx, in_ch, in_sr = self._resolve_input_device(device_name)
            with self._lock:
                if self._buf is None or self._buf.shape != (self._capacity, CAPTURE_CHANNELS):
                    self._buf = np.zeros((self._capacity, CAPTURE_CHANNELS), dtype=np.int16)
                else:
                    self._buf.fill(0)
                self._write_pos = 0
                self._filled = 0
                self._src_rate = in_sr
                self._last_write_qpc = _query_qpc()
                self._last_signal_qpc = 0

            stream = sd.InputStream(
                device=dev_idx,
                samplerate=in_sr,
                channels=in_ch,
                dtype="float32",
                blocksize=1920,
                callback=self._on_audio,
            )
            stream.start()
            self._stream = stream
            self._active_capture_id = get_default_capture_device_id() if device_name is None else None
            self._running = True
            _log.info("Mic %.0fs buffer started (dev=%s, %d Hz, %dch)", self.duration_s, device_name or "Default", in_sr, in_ch)
            return True
        except Exception as exc:
            self.last_error = str(exc)
            _log.warning("Mic %.0fs buffer unavailable (%s): %s", self.duration_s, device_name or "Default", exc)
            self._close_stream_only()
            return False

    def _ensure_watchdog(self) -> None:
        if self._watchdog_thread and self._watchdog_thread.is_alive():
            return
        self._stop_event.clear()
        t = threading.Thread(target=self._watchdog_loop, name="ClipMic-MicWatchdog", daemon=True)
        self._watchdog_thread = t
        t.start()

    def _needs_reconnect(self, last_wall: float, last_mono: float) -> tuple[bool, str]:
        now_wall = time.time()
        now_mono = time.monotonic()
        drift = abs((now_wall - last_wall) - (now_mono - last_mono))
        if drift > 4.0:
            return True, "system wake from sleep"

        if not self._running:
            return True, "mic stream inactive"

        if self._native_handle and self._lib is not None:
            if not self._lib.is_running(self._native_handle):
                return True, "native mic stream stopped or Audiosrv restarted"
        elif self._stream is None:
            return True, "mic stream inactive"
        else:
            try:
                if not self._stream.active:
                    return True, "mic device disconnected or Audiosrv restarted"
            except Exception:
                return True, "mic stream handle error"

        if self.device_name is None:
            cur_id = get_default_capture_device_id()
            if cur_id and self._active_capture_id and cur_id != self._active_capture_id:
                return True, "default microphone changed"

        return False, ""

    def check_health_and_reconnect(self) -> None:
        """Called periodically from unified scanner loop so no separate watchdog thread is needed."""
        with self._ctrl_lock:
            now = time.monotonic()
            need, reason = self._needs_reconnect(time.time(), now)
            if need:
                _log.info("Mic buffer reconnect triggered (%s)", reason)
                self._open_stream(self.device_name)

    def _watchdog_loop(self) -> None:
        backoff = 1.0
        last_wall = time.time()
        last_mono = time.monotonic()
        while not self._stop_event.is_set():
            wait_s = 2.0 if self._running else backoff
            if self._stop_event.wait(wait_s):
                break

            with self._ctrl_lock:
                if self._stop_event.is_set():
                    break
                need, reason = self._needs_reconnect(last_wall, last_mono)
                last_wall = time.time()
                last_mono = time.monotonic()
                if not need:
                    backoff = 1.0
                    continue

                _log.info("Mic buffer reconnect triggered (%s)", reason)
                if self._open_stream(self.device_name):
                    backoff = 1.0
                else:
                    backoff = min(10.0, backoff * 2.0)

    def start(self, device_name: Optional[str] = None, *, auto_reconnect: bool = True) -> bool:
        self._stop_event.set()
        wd = self._watchdog_thread
        if wd is not None and wd is not threading.current_thread() and wd.is_alive():
            wd.join(timeout=0.4)
        self._watchdog_thread = None
        with self._ctrl_lock:
            self._stop_event.clear()
            ok = self._open_stream(device_name)
            if auto_reconnect:
                self._ensure_watchdog()
            return ok

    def set_duration(self, duration_s: float) -> None:
        """Resize the microphone ring buffer in place without dropping the active stream."""
        dur = max(1.0, min(180.0, float(duration_s)))
        new_cap = max(CAPTURE_SAMPLE_RATE, int(round(dur * CAPTURE_SAMPLE_RATE)))
        nh = self._native_handle
        if nh and self._lib is not None:
            self.duration_s = dur
            self._capacity = new_cap
            self._lib.resize(nh, dur)
            return
        with self._lock:
            self.duration_s = dur
            if self._buf is None:
                self._capacity = new_cap
                return
            if new_cap == self._capacity and self._buf.shape == (new_cap, CAPTURE_CHANNELS):
                return
            if self._filled == 0:
                recent = np.zeros((0, CAPTURE_CHANNELS), dtype=np.int16)
            elif self._filled < self._capacity:
                recent = self._buf[:self._filled]
            else:
                pos = self._write_pos
                recent = np.concatenate((self._buf[pos:], self._buf[:pos]), axis=0)
            keep = min(len(recent), new_cap)
            new_buf = np.zeros((new_cap, CAPTURE_CHANNELS), dtype=np.int16)
            if keep > 0:
                new_buf[:keep] = recent[-keep:]
            self._buf = new_buf
            self._capacity = new_cap
            self._filled = keep
            self._write_pos = keep if keep < new_cap else 0

    def stop(self) -> None:
        self._stop_event.set()
        wd = self._watchdog_thread
        if wd is not None and wd is not threading.current_thread() and wd.is_alive():
            wd.join(timeout=0.4)
        self._watchdog_thread = None
        with self._ctrl_lock:
            self._close_stream_only()
            with self._lock:
                self._buf = None
                self._write_pos = 0
                self._filled = 0

    def _on_audio(self, indata, frames: int, _time_info, _status) -> None:
        if not self._running or frames <= 0:
            return
        arr = np.asarray(indata, dtype=np.float32)
        in_n = len(arr)
        if in_n <= 0:
            return

        if self._f32_scratch.shape[0] < in_n:
            self._f32_scratch = np.empty((in_n, CAPTURE_CHANNELS), dtype=np.float32)
            self._i16_scratch = np.empty((in_n, CAPTURE_CHANNELS), dtype=np.int16)

        if arr.ndim == 1:
            stereo = self._f32_scratch[:in_n]
            stereo[:, 0] = arr
            stereo[:, 1] = arr
        elif arr.shape[1] == 1:
            stereo = self._f32_scratch[:in_n]
            mono = arr[:, 0]
            stereo[:, 0] = mono
            stereo[:, 1] = mono
        else:
            stereo = arr[:, :2]

        if self._src_rate != CAPTURE_SAMPLE_RATE and len(stereo) > 1:
            out_n = max(1, int(round(len(stereo) * (CAPTURE_SAMPLE_RATE / float(self._src_rate)))))
            x_old = np.linspace(0.0, 1.0, len(stereo), endpoint=False)
            x_new = np.linspace(0.0, 1.0, out_n, endpoint=False)
            stereo = np.column_stack(
                (
                    np.interp(x_new, x_old, stereo[:, 0]).astype(np.float32),
                    np.interp(x_new, x_old, stereo[:, 1]).astype(np.float32),
                )
            )

        now_qpc = _query_qpc()
        if float(stereo.max()) > 0.015 or float(stereo.min()) < -0.015:
            self._last_signal_qpc = now_qpc

        n = len(stereo)
        if self._f32_scratch.shape[0] < n:
            self._f32_scratch = np.empty((n, CAPTURE_CHANNELS), dtype=np.float32)
            self._i16_scratch = np.empty((n, CAPTURE_CHANNELS), dtype=np.int16)

        fbuf = self._f32_scratch[:n]
        np.clip(stereo, -1.0, 1.0, out=fbuf)
        fbuf *= np.float32(32767.0)
        np.rint(fbuf, out=fbuf)
        i16 = self._i16_scratch[:n]
        np.copyto(i16, fbuf, casting="unsafe")

        with self._lock:
            buf = self._buf
            if buf is None:
                return
            cap = self._capacity
            if n >= cap:
                buf[:] = i16[-cap:]
                self._write_pos = 0
                self._filled = cap
            else:
                end = self._write_pos + n
                if end <= cap:
                    buf[self._write_pos:end] = i16
                else:
                    first = cap - self._write_pos
                    buf[self._write_pos:] = i16[:first]
                    buf[:n - first] = i16[first:]
                self._write_pos = end % cap
                self._filled = min(cap, self._filled + n)
            self._last_write_qpc = now_qpc

    def ms_since_signal(self) -> int:
        nh = self._native_handle
        if nh and self._lib is not None:
            return self._lib.ms_since_signal(nh)
        sig = self._last_signal_qpc
        if sig <= 0:
            return -1
        now = _query_qpc()
        if now <= sig:
            return 0
        return int(((now - sig) * 1000) // _query_qpc_freq())

    def snapshot(self) -> tuple[np.ndarray, int, int, int]:
        nh = self._native_handle
        if nh and self._lib is not None:
            return self._lib.snapshot(nh, self._capacity)
        freq = _query_qpc_freq()
        with self._lock:
            buf = self._buf
            if buf is None or self._filled == 0:
                return np.zeros((0, CAPTURE_CHANNELS), dtype=np.float32), CAPTURE_SAMPLE_RATE, _query_qpc(), freq
            if self._filled < self._capacity:
                raw = buf[:self._filled].copy()
            else:
                pos = self._write_pos
                raw = np.concatenate((buf[pos:], buf[:pos]), axis=0)
            end_qpc = self._last_write_qpc or _query_qpc()
        data = raw.astype(np.float32)
        data *= np.float32(1.0 / 32768.0)
        return data, CAPTURE_SAMPLE_RATE, end_qpc, freq


def measure_channel_levels(audio_f32: np.ndarray, sample_rate: int = CAPTURE_SAMPLE_RATE) -> tuple[float, float]:
    """Return (peak_dbfs, max_200ms_rms_dbfs) for float32 audio in [-1, 1]."""
    arr = np.asarray(audio_f32, dtype=np.float32)
    if arr.size == 0:
        return -120.0, -120.0
    mono = arr.mean(axis=1) if arr.ndim > 1 else arr
    peak = float(np.max(np.abs(mono)))
    if peak <= 1e-7:
        return -120.0, -120.0
    peak_db = float(20.0 * np.log10(peak))

    win = max(1, int(sample_rate * 0.2))
    n = len(mono)
    if n <= win:
        rms = float(np.sqrt(np.mean(mono * mono)))
    else:
        usable = (n // win) * win
        blocks = mono[:usable].reshape(-1, win)
        rms_vals = np.sqrt(np.mean(blocks * blocks, axis=1))
        rms = float(np.max(rms_vals))
        if usable < n:
            tail = mono[usable:]
            rms = max(rms, float(np.sqrt(np.mean(tail * tail))))
    rms_db = float(20.0 * np.log10(max(rms, 1e-7)))
    return peak_db, rms_db


def is_channel_audible(
    audio_f32: np.ndarray,
    kind: str,
    sample_rate: int = CAPTURE_SAMPLE_RATE,
) -> tuple[bool, float, float]:
    """Determine whether a channel snapshot contains real sound above its noise floor.

    Uses a stricter noise gate for Microphone channels so room hiss doesn't trigger false positives.
    """
    peak_db, rms_db = measure_channel_levels(audio_f32, sample_rate)
    if kind == "mic":
        audible = (peak_db > -36.0) and (rms_db > -44.0)
    else:
        audible = (peak_db > -55.0) and (rms_db > -60.0)
    return audible, peak_db, rms_db


def _to_stereo_f32(audio: np.ndarray, target_len: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0 if target_len is None else target_len, CAPTURE_CHANNELS), dtype=np.float32)
    if arr.ndim == 1:
        out = np.column_stack((arr, arr)).astype(np.float32, copy=True)
    elif arr.shape[1] == 1:
        out = np.repeat(arr, 2, axis=1).astype(np.float32, copy=True)
    else:
        out = arr[:, :2].astype(np.float32, copy=True)
    if target_len is not None:
        if len(out) < target_len:
            padded = np.zeros((target_len, CAPTURE_CHANNELS), dtype=np.float32)
            padded[target_len - len(out):] = out
            return padded
        if len(out) > target_len:
            return out[-target_len:].copy()
    return out


def _shift_1d(x: np.ndarray, lag: int) -> np.ndarray:
    n = len(x)
    if lag == 0:
        return x
    out = np.zeros(n, dtype=np.float32)
    if lag > 0:
        if lag < n:
            out[lag:] = x[: n - lag]
    else:
        shift = -lag
        if shift < n:
            out[: n - shift] = x[shift:]
    return out


def _fit_reference_chunk(
    y_seg: np.ndarray,
    r_seg: np.ndarray,
    *,
    max_lag: int,
    taps: int = 11,
    min_corr: float = 0.08,
    reg_factor: float = 1e-7,
) -> np.ndarray:
    """Estimate the exact contribution of `r_seg` inside `y_seg` for one audio chunk.

    Uses active-frame correlation (so calm/short speech is never drowned out by silence),
    then compares a flat-frequency 1-tap scalar match (ideal for 48 kHz Windows mixes, ~40+ dB)
    against a sharp low-regularization 11-tap FIR (for 44.1 kHz resampling or mild headset EQ),
    picking FIR only when it meaningfully beats 1-tap. Strictly non-amplifying.
    """
    n = len(y_seg)
    if n < 64:
        return np.zeros_like(y_seg)

    y_m = y_seg.mean(axis=1)
    r_m = r_seg.mean(axis=1)
    r_energy = float(np.dot(r_m, r_m))
    y_energy = float(np.dot(y_m, y_m))
    if r_energy < 1e-7 * n or y_energy < 1e-8 * n:
        return np.zeros_like(y_seg)

    # Fast coarse lag via 4x boxcar-averaged FFT (~12 kHz, anti-aliased), then exact 48 kHz refinement
    ml = min(max_lag, n // 2)
    dec = 4 if n >= 8192 and ml >= 16 else 1
    if dec > 1:
        nd = n // dec
        y_d = y_m[: nd * dec].reshape(nd, dec).mean(axis=1)
        r_d = r_m[: nd * dec].reshape(nd, dec).mean(axis=1)
        nfft_d = 1 << (2 * nd - 1).bit_length()
        xc_d = np.fft.irfft(np.fft.rfft(y_d, n=nfft_d) * np.conj(np.fft.rfft(r_d, n=nfft_d)), n=nfft_d)
        ml_d = min(ml // dec + 2, nd // 2)
        win_d = np.concatenate((xc_d[nfft_d - ml_d : nfft_d], xc_d[: ml_d + 1]))
        coarse_lag = (int(np.argmax(np.abs(win_d))) - ml_d) * dec
        # Refine exact integer lag at full 48 kHz in [coarse_lag - 8, coarse_lag + 8]
        best_lag = coarse_lag
        best_val = -1.0
        lo = max(-ml, coarse_lag - 8)
        hi = min(ml, coarse_lag + 8)
        for cand in range(lo, hi + 1):
            if cand > 0:
                val = abs(float(np.dot(y_m[cand:], r_m[: n - cand])))
            elif cand < 0:
                s = -cand
                val = abs(float(np.dot(y_m[: n - s], r_m[s:])))
            else:
                val = abs(float(np.dot(y_m, r_m)))
            if val > best_val:
                best_val = val
                best_lag = cand
        lag = best_lag
        peak_val = best_val
    else:
        nfft = 1 << (2 * n - 1).bit_length()
        xcorr = np.fft.irfft(np.fft.rfft(y_m, n=nfft) * np.conj(np.fft.rfft(r_m, n=nfft)), n=nfft)
        win = np.concatenate((xcorr[nfft - ml : nfft], xcorr[: ml + 1]))
        peak_idx = int(np.argmax(np.abs(win)))
        lag = peak_idx - ml
        peak_val = float(abs(win[peak_idx]))

    # Measure correlation over active speech/audio blocks of the aligned reference
    rm_al = _shift_1d(r_m, lag)
    blk = 960  # 20 ms at 48 kHz
    nb = n // blk
    if nb >= 2:
        r_blk = np.sqrt(np.mean(rm_al[: nb * blk].reshape(nb, blk) ** 2, axis=1))
        thr = max(1e-4, 0.08 * float(r_blk.max()))
        act_b = r_blk > thr
        if np.any(act_b):
            act = np.repeat(act_b, blk)
            y_act = y_m[: nb * blk][act]
            r_act = rm_al[: nb * blk][act]
            ye_act = float(np.dot(y_act, y_act))
            re_act = float(np.dot(r_act, r_act))
            corr = abs(float(np.dot(y_act, r_act))) / (float(np.sqrt(ye_act * re_act)) + 1e-12)
        else:
            corr = peak_val / (float(np.sqrt(y_energy * r_energy)) + 1e-12)
    else:
        corr = peak_val / (float(np.sqrt(y_energy * r_energy)) + 1e-12)

    if corr < min_corr:
        return np.zeros_like(y_seg)

    taps_eff = max(3, int(taps) | 1)
    if taps_eff >= n // 2:
        taps_eff = max(3, (n // 4) | 1)
    half = taps_eff // 2
    idx_grid = np.abs(np.arange(taps_eff)[:, None] - np.arange(taps_eff)[None, :])
    diag_idx = np.diag_indices(taps_eff)

    y_hat = np.zeros_like(y_seg)
    for c in range(CAPTURE_CHANNELS):
        r_al = _shift_1d(r_seg[:, c], lag)
        e_rc = float(np.dot(r_al, r_al))
        yc = y_seg[:, c]
        e_yc = float(np.dot(yc, yc))
        if e_rc < 1e-8 * n or e_yc < 1e-9 * n:
            continue

        # 1. Exact flat-frequency 1-tap scalar match (zero high-frequency consonant blur)
        alpha = float(np.dot(yc, r_al)) / (e_rc + 1e-12)
        best_yh: Optional[np.ndarray] = None
        best_e = e_yc
        if -4.0 <= alpha <= 4.0:
            yh_1 = (alpha * r_al).astype(np.float32)
            e_1 = float(np.dot(yc - yh_1, yc - yh_1))
            if e_1 < best_e:
                best_yh = yh_1
                best_e = e_1

        # 2. Sharp low-regularization FIR via direct time-domain dot products (no full-length FFT)
        ac = np.empty(taps_eff, dtype=np.float64)
        ac[0] = e_rc
        for k in range(1, taps_eff):
            ac[k] = float(np.dot(r_al[k:], r_al[: n - k]))
        p_vec = np.empty(taps_eff, dtype=np.float64)
        for k in range(taps_eff):
            m = k - half
            if m > 0:
                p_vec[k] = float(np.dot(yc[m:], r_al[: n - m]))
            elif m < 0:
                s = -m
                p_vec[k] = float(np.dot(yc[: n - s], r_al[s:]))
            else:
                p_vec[k] = float(np.dot(yc, r_al))

        A = ac[idx_grid].copy()
        A[diag_idx] += max(1e-9, reg_factor * float(ac[0]))
        try:
            h = np.linalg.solve(A, p_vec).astype(np.float32)
        except np.linalg.LinAlgError:
            h = None

        if h is not None and float(np.dot(h, h)) <= 16.0:
            yh_f = np.convolve(r_al, h, mode="same").astype(np.float32)
            e_f = float(np.dot(yc - yh_f, yc - yh_f))
            # Prefer sharp FIR over flat 1-tap only when it beats 1-tap by >= 0.5% of removed energy
            # (e.g. fractional-sample delay or 44.1->48 kHz resampling on another PC)
            removed_1 = max(0.0, e_yc - best_e)
            if best_yh is None or (e_f < best_e - 0.005 * removed_1):
                if e_f < e_yc:
                    best_yh = yh_f

        if best_yh is not None:
            y_hat[:, c] = best_yh

    return y_hat


def _active_max_corr(a: np.ndarray, b: np.ndarray, *, max_lag: int) -> float:
    """Return max active-frame normalized correlation between stereo float32 tracks a and b within ±max_lag."""
    n = min(len(a), len(b))
    if n < 64:
        return 0.0
    am = a[-n:].mean(axis=1)
    bm = b[-n:].mean(axis=1)
    ae = float(np.dot(am, am))
    be = float(np.dot(bm, bm))
    if ae < 1e-7 * n or be < 1e-7 * n:
        return 0.0
    ml = min(max_lag, n // 2)
    dec = 4 if n >= 8192 and ml >= 16 else 1
    if dec > 1:
        nd = n // dec
        ad = am[: nd * dec].reshape(nd, dec).mean(axis=1)
        bd = bm[: nd * dec].reshape(nd, dec).mean(axis=1)
        nfft_d = 1 << (2 * nd - 1).bit_length()
        xc_d = np.fft.irfft(np.fft.rfft(ad, n=nfft_d) * np.conj(np.fft.rfft(bd, n=nfft_d)), n=nfft_d)
        ml_d = min(ml // dec + 2, nd // 2)
        win_d = np.concatenate((xc_d[nfft_d - ml_d : nfft_d], xc_d[: ml_d + 1]))
        coarse = (int(np.argmax(np.abs(win_d))) - ml_d) * dec
        best_lag = coarse
        best_val = -1.0
        for cand in range(max(-ml, coarse - 8), min(ml, coarse + 8) + 1):
            if cand > 0:
                val = abs(float(np.dot(am[cand:], bm[: n - cand])))
            elif cand < 0:
                s = -cand
                val = abs(float(np.dot(am[: n - s], bm[s:])))
            else:
                val = abs(float(np.dot(am, bm)))
            if val > best_val:
                best_val = val
                best_lag = cand
        lag = best_lag
        peak_val = best_val
    else:
        nfft = 1 << (2 * n - 1).bit_length()
        xc = np.fft.irfft(np.fft.rfft(am, n=nfft) * np.conj(np.fft.rfft(bm, n=nfft)), n=nfft)
        win = np.concatenate((xc[nfft - ml : nfft], xc[: ml + 1]))
        pi = int(np.argmax(np.abs(win)))
        lag = pi - ml
        peak_val = float(abs(win[pi]))

    bm_al = _shift_1d(bm, lag)
    blk = 960
    nb = n // blk
    if nb >= 2:
        a_blk = np.sqrt(np.mean(am[: nb * blk].reshape(nb, blk) ** 2, axis=1))
        b_blk = np.sqrt(np.mean(bm_al[: nb * blk].reshape(nb, blk) ** 2, axis=1))
        act_b = (a_blk > max(1e-4, 0.08 * float(a_blk.max()))) | (b_blk > max(1e-4, 0.08 * float(b_blk.max())))
        if np.any(act_b):
            act = np.repeat(act_b, blk)
            aa = am[: nb * blk][act]
            bb = bm_al[: nb * blk][act]
            return abs(float(np.dot(aa, bb))) / (float(np.sqrt(float(np.dot(aa, aa)) * float(np.dot(bb, bb)))) + 1e-12)
    return peak_val / (float(np.sqrt(ae * be)) + 1e-12)


def _is_slot_contained_in_track(
    slot: np.ndarray,
    ref: np.ndarray,
    sample_rate: int = CAPTURE_SAMPLE_RATE,
    *,
    max_lag: int = 19200,
    match_corr: float = 0.55,
) -> bool:
    """Return True if pre-mix `slot` is already contained inside per-app track `ref`.

    Uses regularized GCC-PHAT (phase-whitened cross-correlation) + positive regression slope
    on the slot's active frames so:
      - Quiet secondary game streams buried under loud explosions (e.g. CoD 3D/announcer bus)
        are still recognized as already inside `Cod` (preventing comb-filtered double audio!).
      - Independent hidden in-game voice chat (even at the exact same vocal pitch) has no
        coherent phase spike and is preserved cleanly.
      - Discord / background app streams are rejected 100%.
    """
    n = min(len(slot), len(ref))
    if n < 64:
        return False
    am = slot[-n:].mean(axis=1).astype(np.float64)
    bm = ref[-n:].mean(axis=1).astype(np.float64)
    ae = float(np.dot(am, am))
    be = float(np.dot(bm, bm))
    if ae < 1e-7 * n or be < 1e-7 * n:
        return False

    blk = 960
    nb = n // blk
    act_mask: Optional[np.ndarray] = None
    if nb >= 2:
        a_blk = np.sqrt(np.mean(am[: nb * blk].reshape(nb, blk) ** 2, axis=1))
        act_a = a_blk > max(1e-4, 0.08 * float(a_blk.max()))
        if np.any(act_a):
            act_mask = np.repeat(act_a, blk)

    ml = min(max_lag, n // 2)
    dec = 4 if n >= 48000 and ml >= 16 else (2 if n >= 16384 and ml >= 8 else 1)
    if dec > 1:
        nd = n // dec
        ad = am[: nd * dec].reshape(nd, dec).mean(axis=1)
        bd = bm[: nd * dec].reshape(nd, dec).mean(axis=1)
    else:
        nd = n
        ad, bd = am, bm

    nfft = 1 << (2 * nd - 1).bit_length()
    Fa = np.fft.rfft(ad, n=nfft)
    Fb = np.fft.rfft(bd, n=nfft)
    G = Fa * np.conj(Fb)
    mag = np.abs(G)
    reg = 0.02 * float(np.mean(mag)) + 1e-12
    phat = np.fft.irfft(G / (mag + reg), n=nfft)
    ml_d = min(ml // dec + 2, nd // 2)
    win = np.concatenate((phat[nfft - ml_d : nfft], phat[: ml_d + 1]))
    pi = int(np.argmax(win))
    peak_phat = float(win[pi])
    excl = max(4, int(round(0.010 * sample_rate / dec)))
    mask_sl = np.ones(len(win), dtype=bool)
    mask_sl[max(0, pi - excl) : min(len(win), pi + excl + 1)] = False
    noise_rms = float(np.sqrt(np.mean(win[mask_sl] ** 2))) + 1e-12 if np.any(mask_sl) else 1e-12
    phat_snr = peak_phat / noise_rms

    coarse = (pi - ml_d) * dec
    best_lag = coarse
    best_dot = -1e30
    search_r = max(4, dec * 2)
    for cand in range(max(-ml, coarse - search_r), min(ml, coarse + search_r) + 1):
        if cand > 0:
            val = float(np.dot(am[cand:], bm[: n - cand]))
        elif cand < 0:
            s = -cand
            val = float(np.dot(am[: n - s], bm[s:]))
        else:
            val = float(np.dot(am, bm))
        if val > best_dot:
            best_dot = val
            best_lag = cand

    bm_al = _shift_1d(bm, best_lag)
    if act_mask is not None:
        aa = am[: nb * blk][act_mask]
        bb = bm_al[: nb * blk][act_mask]
    else:
        aa, bb = am, bm_al

    dot_ab = float(np.dot(aa, bb))
    aa_e = float(np.dot(aa, aa)) + 1e-12
    bb_e = float(np.dot(bb, bb)) + 1e-12
    corr = dot_ab / float(np.sqrt(aa_e * bb_e))
    alpha = dot_ab / aa_e

    if corr >= match_corr and alpha > 0.0:
        return True
    if phat_snr >= 12.0 and corr >= 0.12 and 0.15 <= alpha <= 3.0:
        return True
    return False


def isolate_premix_game_voice(
    premix_slots: list[tuple[int, np.ndarray]],
    game_tracks: list[np.ndarray],
    app_tracks: list[np.ndarray],
    sample_rate: int = CAPTURE_SAMPLE_RATE,
    *,
    match_corr: float = 0.55,
    max_lag_ms: float = 400.0,
) -> tuple[Optional[np.ndarray], bool]:
    """Tier 1 zero-compromise isolation from Pre-Mix Render SFX slots (0.000% Discord bleed).

    Because Windows instantiates Render SFX per stream BEFORE mixing, CoD's COMMUNICATIONS voice
    stream and Discord's stream live in completely separate slots and never mix together:
      - Any slot matching a non-game app (Discord, Chrome, Spotify, ...) is rejected 100%.
      - Any slot already contained inside a per-app game track (including quieter secondary SFX
        buses buried under explosions) is skipped so it is never comb-filtered / double-added.
      - Remaining audible slots (isolated in-game voice chat) are mixed cleanly with the primary game.
    Returns (clean_float32_audio_or_None, has_hidden_voice).
    """
    if not premix_slots or not game_tracks:
        return None, False

    primary_game = _to_stereo_f32(game_tracks[0])
    n = len(primary_game)
    if n < 64:
        return None, False

    max_lag = max(1, int(round(sample_rate * max_lag_ms / 1000.0)))
    norm_apps = [_to_stereo_f32(a, n) for a in app_tracks if np.asarray(a).size > 0]
    norm_games = [_to_stereo_f32(g, n) for g in game_tracks if np.asarray(g).size > 0]

    pure_voice_slots: list[np.ndarray] = []
    for _mode, raw_slot in premix_slots:
        slot = _to_stereo_f32(raw_slot, n)
        ok, pk_db, rms_db = is_channel_audible(slot, "game", sample_rate)
        if not ok or pk_db < -42.0 or rms_db < -50.0:
            continue

        # 1. Reject 100% of any slot belonging to Discord / Chrome / background apps
        is_app = False
        for app_a in norm_apps:
            if _is_slot_contained_in_track(slot, app_a, sample_rate, max_lag=max_lag, match_corr=match_corr):
                is_app = True
                break
        if is_app:
            continue

        # 2. Skip slots that are already contained in per-app game loopback (even quiet secondary buses)
        is_game_sfx = False
        for game_a in norm_games:
            if _is_slot_contained_in_track(slot, game_a, sample_rate, max_lag=max_lag, match_corr=match_corr):
                is_game_sfx = True
                break
        if is_game_sfx:
            continue

        # 3. Pure isolated hidden voice slot (zero Discord, zero double-audio comb filtering!)
        pure_voice_slots.append(slot)

    if not pure_voice_slots:
        return None, False

    # Soft-limited float32 mix of 100%-pure game SFX + 100%-pure isolated voice slots
    acc = primary_game.copy()
    for vs in pure_voice_slots:
        acc += vs
    thr = np.float32(0.85)
    headroom = np.float32(0.135)
    abs_acc = np.abs(acc)
    over = abs_acc > thr
    if np.any(over):
        excess = (abs_acc[over] - thr) / headroom
        acc[over] = np.copysign(thr + headroom * np.tanh(excess), acc[over])
    np.clip(acc, -0.999, 0.999, out=acc)
    return acc, True


def _fit_reference_overlap_add(
    est_y: np.ndarray,
    ref: np.ndarray,
    sample_rate: int = CAPTURE_SAMPLE_RATE,
    *,
    max_lag_ms: float = 500.0,
    chunk_s: float = 2.0,
    filter_taps: int = 11,
    min_corr: float = 0.08,
) -> np.ndarray:
    """Fit `ref` inside `est_y` using 50%-overlapping Hann chunks with a global active-frame anchor."""
    n = len(est_y)
    if n < 64:
        return np.zeros_like(est_y)

    chunk_n = max(4096, int(round(chunk_s * sample_rate)))
    max_lag = max(1, int(round(sample_rate * max_lag_ms / 1000.0)))

    if n <= int(chunk_n * 1.25):
        return _fit_reference_chunk(
            est_y,
            ref,
            max_lag=min(max_lag, n // 2),
            taps=filter_taps,
            min_corr=min_corr,
        )

    # Compute a lightweight global anchor on active regions so short edge speech at a chunk
    # boundary never falls back to zero and leaks a partial Discord burst.
    anchor_lag: Optional[int] = None
    anchor_alphas: Optional[tuple[float, float]] = None
    y_m = est_y.mean(axis=1)
    r_m = ref.mean(axis=1)
    if float(np.dot(r_m, r_m)) >= 1e-7 * n and float(np.dot(y_m, y_m)) >= 1e-8 * n:
        nd = n // 8
        if nd >= 256:
            yd = y_m[: nd * 8].reshape(nd, 8).mean(axis=1)
            rd = r_m[: nd * 8].reshape(nd, 8).mean(axis=1)
            nfft_d = 1 << (2 * nd - 1).bit_length()
            xc_d = np.fft.irfft(np.fft.rfft(yd, n=nfft_d) * np.conj(np.fft.rfft(rd, n=nfft_d)), n=nfft_d)
            ml_d = min(max_lag // 8 + 2, nd // 2)
            win_d = np.concatenate((xc_d[nfft_d - ml_d : nfft_d], xc_d[: ml_d + 1]))
            coarse = (int(np.argmax(np.abs(win_d))) - ml_d) * 8
            best_lag = coarse
            best_val = -1.0
            ml_eff = min(max_lag, n // 2)
            for cand in range(max(-ml_eff, coarse - 12), min(ml_eff, coarse + 12) + 1):
                if cand > 0:
                    val = abs(float(np.dot(y_m[cand:], r_m[: n - cand])))
                elif cand < 0:
                    s = -cand
                    val = abs(float(np.dot(y_m[: n - s], r_m[s:])))
                else:
                    val = abs(float(np.dot(y_m, r_m)))
                if val > best_val:
                    best_val = val
                    best_lag = cand
            rm_al = _shift_1d(r_m, best_lag)
            corr_g = best_val / (float(np.sqrt(float(np.dot(y_m, y_m)) * float(np.dot(r_m, r_m)))) + 1e-12)
            if corr_g >= min_corr * 0.75:
                al = []
                for c in range(CAPTURE_CHANNELS):
                    ra = _shift_1d(ref[:, c], best_lag)
                    er = float(np.dot(ra, ra))
                    a = float(np.dot(est_y[:, c], ra)) / (er + 1e-12) if er > 1e-8 * n else 0.0
                    al.append(a if -4.0 <= a <= 4.0 else 0.0)
                anchor_lag = best_lag
                anchor_alphas = (al[0], al[1])

    hop_n = chunk_n // 2
    hann = np.hanning(chunk_n).astype(np.float32)[:, None]
    yh_acc = np.zeros_like(est_y)
    w_acc = np.zeros((n, 1), dtype=np.float32)

    starts = list(range(0, n - chunk_n + 1, hop_n))
    if not starts or starts[-1] + chunk_n < n:
        starts.append(max(0, n - chunk_n))

    for s in starts:
        e = s + chunk_n
        yh_c = _fit_reference_chunk(
            est_y[s:e],
            ref[s:e],
            max_lag=min(max_lag, chunk_n // 2),
            taps=filter_taps,
            min_corr=min_corr,
        )
        # If local chunk missed brief edge speech, apply the verified global anchor when non-amplifying
        if anchor_lag is not None and anchor_alphas is not None and float(np.sum(yh_c * yh_c)) < 1e-10:
            r_seg = ref[s:e]
            if float(np.sum(r_seg * r_seg)) >= 1e-7 * chunk_n:
                cand_yh = np.zeros_like(yh_c)
                for c in range(CAPTURE_CHANNELS):
                    ra = _shift_1d(r_seg[:, c], anchor_lag)
                    yc = est_y[s:e, c]
                    pred = (anchor_alphas[c] * ra).astype(np.float32)
                    if float(np.dot(yc - pred, yc - pred)) < float(np.dot(yc, yc)):
                        cand_yh[:, c] = pred
                yh_c = cand_yh
        yh_acc[s:e] += yh_c * hann
        w_acc[s:e] += hann

    mask = w_acc[:, 0] > 1e-6
    yh_acc[mask] /= w_acc[mask]
    return yh_acc


def extract_clean_game_voice(
    system_audio: np.ndarray,
    app_tracks: list[np.ndarray],
    game_tracks: list[np.ndarray],
    sample_rate: int = CAPTURE_SAMPLE_RATE,
    *,
    max_lag_ms: float = 500.0,
    filter_taps: int = 11,
) -> tuple[np.ndarray, bool]:
    """Produce a clean `<Game> + Voice` track and dynamically detect hidden in-game voice chat.

    Two-stage algorithm (zero VB-Cable, works dynamically on any PC / any game):
      1. Temporarily subtract raw per-app `game_tracks` from an estimation copy `est_y` so loud
         gunfire/SFX never drowns out calm Discord speech during alignment.
      2. Fit & subtract every non-game `app_track` (Discord, Chrome, Spotify, ...) against `est_y`
         in 2s overlapping chunks and subtract that exact contribution from the headset mix `out`.
      3. Inspect the leftover residual `est_y` (audio in headset that was in NEITHER `game_tracks`
         NOR `app_tracks`). If >= 400 ms of real voice energy remains significantly above the
         subtraction floor, return `has_hidden_voice=True` so ClipMic auto-selects `<Game> + Voice`;
         otherwise return `has_hidden_voice=False` so games whose per-app capture already gets
         everything (e.g. Fortnite, CS2, Overwatch) stay on their 100%-pure per-app track.
    """
    out = _to_stereo_f32(system_audio)
    n = len(out)
    if n < 64:
        return np.clip(out, -1.0, 1.0), False

    est_y = out.copy()
    removed_total = np.zeros_like(out)

    # Stage 1: temporarily strip per-app game tracks from est_y (never from `out`!)
    for raw_game in game_tracks:
        g = _to_stereo_f32(raw_game, n)
        if float(np.sum(g * g)) < 1e-7 * n:
            continue
        yh_g = _fit_reference_overlap_add(
            est_y,
            g,
            sample_rate,
            max_lag_ms=max_lag_ms,
            filter_taps=filter_taps,
            min_corr=0.06,
        )
        est_y -= yh_g
        removed_total += yh_g

    # Stage 2: fit non-game apps (Discord, Chrome, ...) on game-free est_y and erase from `out`
    for raw_app in app_tracks:
        a = _to_stereo_f32(raw_app, n)
        if float(np.sum(a * a)) < 1e-7 * n:
            continue
        yh_a = _fit_reference_overlap_add(
            est_y,
            a,
            sample_rate,
            max_lag_ms=max_lag_ms,
            filter_taps=filter_taps,
            min_corr=0.10,
        )
        est_y -= yh_a
        out -= yh_a
        removed_total += yh_a

    # Stage 3: dynamically detect whether genuine hidden in-game voice exists in `est_y`
    win = max(1, int(round(0.2 * sample_rate)))  # 200 ms windows
    nb = n // win
    qualifying_blocks = 0
    if nb >= 1:
        extra_m = est_y[: nb * win].mean(axis=1).reshape(nb, win)
        rem_m = removed_total[: nb * win].mean(axis=1).reshape(nb, win)
        extra_rms = np.sqrt(np.mean(extra_m * extra_m, axis=1))
        rem_rms = np.sqrt(np.mean(rem_m * rem_m, axis=1))
        # Must be clearly audible (> -36.5 dBFS) AND well above the ~1-2% subtraction floor
        hit = (extra_rms > 0.015) & (extra_rms > 0.18 * rem_rms)
        qualifying_blocks = int(np.sum(hit))

    has_hidden_voice = qualifying_blocks >= 2
    np.clip(out, -1.0, 1.0, out=out)
    return out, has_hidden_voice


def subtract_reference_tracks(
    system_audio: np.ndarray,
    ref_tracks: list[np.ndarray],
    sample_rate: int = CAPTURE_SAMPLE_RATE,
    *,
    protect_tracks: Optional[list[np.ndarray]] = None,
    max_lag_ms: float = 500.0,
    filter_taps: int = 11,
    min_corr: float = 0.08,
) -> np.ndarray:
    """Subtract known per-app reference tracks (e.g., Discord, Chrome) from a system loopback mix."""
    out = _to_stereo_f32(system_audio)
    n = len(out)
    if n < 64 or not ref_tracks:
        return np.clip(out, -1.0, 1.0)

    est_y = out.copy()
    if protect_tracks:
        for raw_p in protect_tracks:
            p = _to_stereo_f32(raw_p, n)
            if float(np.sum(p * p)) < 1e-7 * n:
                continue
            est_y -= _fit_reference_overlap_add(
                est_y, p, sample_rate, max_lag_ms=max_lag_ms, filter_taps=filter_taps, min_corr=0.06
            )

    for raw_ref in ref_tracks:
        r = _to_stereo_f32(raw_ref, n)
        if float(np.sum(r * r)) < 1e-7 * n:
            continue
        yh = _fit_reference_overlap_add(
            est_y, r, sample_rate, max_lag_ms=max_lag_ms, filter_taps=filter_taps, min_corr=min_corr
        )
        est_y -= yh
        out -= yh

    np.clip(out, -1.0, 1.0, out=out)
    return out


def mix_float_tracks(tracks: list[np.ndarray]) -> np.ndarray:
    """Sum time-aligned float32 stereo tracks with a clean soft limiter so summing never clips.

    Returns int16 stereo array ready for WAV export / TrimDialog.
    Single tracks under -1.4 dBFS pass bit-transparently; multi-track peaks smoothly soft-limit.
    """
    if not tracks:
        return np.zeros((0, CAPTURE_CHANNELS), dtype=np.int16)

    max_len = max(len(t) for t in tracks)
    if max_len == 0:
        return np.zeros((0, CAPTURE_CHANNELS), dtype=np.int16)

    acc = np.zeros((max_len, CAPTURE_CHANNELS), dtype=np.float32)
    for t in tracks:
        arr = np.asarray(t, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.column_stack((arr, arr))
        elif arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
        n = len(arr)
        if n > 0:
            # Right-align shorter tracks to the common end instant
            acc[max_len - n:] += arr

    # Transparent soft-limiter above 0.85 linear (~-1.4 dBFS) with 0.985 ceiling
    thr = np.float32(0.85)
    headroom = np.float32(0.135)
    abs_acc = np.abs(acc)
    over = abs_acc > thr
    if np.any(over):
        excess = (abs_acc[over] - thr) / headroom
        limited = thr + headroom * np.tanh(excess)
        acc[over] = np.copysign(limited, acc[over])

    np.clip(acc, -0.999, 0.999, out=acc)
    return np.round(acc * 32767.0).astype(np.int16)


def _compute_mini_peaks(audio_f32: np.ndarray, bins: int = 120) -> np.ndarray:
    if audio_f32.size == 0:
        return np.zeros(bins, dtype=np.float32)
    mono = audio_f32.mean(axis=1) if audio_f32.ndim > 1 else audio_f32
    abs_m = np.abs(mono)
    n = len(abs_m)
    if n < bins:
        out = np.zeros(bins, dtype=np.float32)
        out[:n] = abs_m
    else:
        usable = (n // bins) * bins
        out = abs_m[:usable].reshape(bins, -1).max(axis=1).astype(np.float32)
    m = float(out.max())
    if m > 1e-6:
        out = out / m
    return out


@dataclass
class ChannelClip:
    key: str
    name: str
    kind: str  # "game_voice" | "game" | "app" | "mic" | "system"
    audio: np.ndarray  # float32 (N, 2)
    sample_rate: int
    peak_db: float
    rms_db: float
    ms_since_signal: int
    mini_peaks: np.ndarray
    auto_select: bool = True


class CaptureSnapshot:
    """Frozen, time-aligned 30s multi-channel snapshot kept alive across Picker <-> Trim round-trips."""

    def __init__(self, sample_rate: int, channels: list[ChannelClip]) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = list(channels)
        self.created_at = time.monotonic()
        self.duration_s = (
            max((len(c.audio) for c in self.channels), default=0) / float(self.sample_rate)
            if self.sample_rate > 0
            else 0.0
        )

    @property
    def is_empty(self) -> bool:
        return len(self.channels) == 0

    def channel_by_key(self, key: str) -> Optional[ChannelClip]:
        for ch in self.channels:
            if ch.key == key:
                return ch
        return None

    def default_selected_keys(self) -> list[str]:
        return choose_default_channels(self.channels)

    def fast_clip_selected_keys(self) -> list[str]:
        return choose_fast_clip_channels(self.channels)

    def slice_seconds(self, seconds: float) -> CaptureSnapshot:
        """Return a new CaptureSnapshot containing at most the last `seconds` of each channel."""
        target_frames = max(1, int(round(seconds * self.sample_rate))) if self.sample_rate > 0 else 1
        sliced_channels: list[ChannelClip] = []
        for ch in self.channels:
            audio = ch.audio[-target_frames:].copy() if len(ch.audio) > target_frames else ch.audio.copy()
            peak_db, rms_db = measure_channel_levels(audio, ch.sample_rate)
            sliced_channels.append(
                ChannelClip(
                    key=ch.key,
                    name=ch.name,
                    kind=ch.kind,
                    audio=audio,
                    sample_rate=ch.sample_rate,
                    peak_db=peak_db,
                    rms_db=rms_db,
                    ms_since_signal=ch.ms_since_signal,
                    mini_peaks=_compute_mini_peaks(audio),
                )
            )
        return CaptureSnapshot(self.sample_rate, sliced_channels)

    def mix(self, selected_keys: list[str]) -> tuple[np.ndarray, int]:
        by_key = {c.key: c.audio for c in self.channels}
        tracks = [by_key[k] for k in selected_keys if k in by_key]
        return mix_float_tracks(tracks), self.sample_rate

    def release(self) -> None:
        for ch in self.channels:
            ch.audio = np.zeros((0, CAPTURE_CHANNELS), dtype=np.float32)
            ch.mini_peaks = np.zeros(0, dtype=np.float32)
        self.channels.clear()


def save_snapshot_bundle(snapshot: CaptureSnapshot, dest_dir: Path, selected_keys: list[str]) -> None:
    """Persist a CaptureSnapshot's raw tracks and metadata to dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    sr = int(snapshot.sample_rate)
    channels_meta: list[dict] = []
    for i, ch in enumerate(snapshot.channels):
        fname = f"ch_{i}.wav"
        arr = np.asarray(ch.audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.column_stack((arr, arr))
        elif arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
        clamped = np.clip(arr, -1.0, 1.0)
        pcm = np.round(clamped * 32767.0).astype(np.int16)
        with wave.open(str(dest_dir / fname), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        channels_meta.append(
            {
                "key": str(ch.key),
                "name": str(ch.name),
                "kind": str(ch.kind),
                "file": fname,
                "peak_db": float(ch.peak_db),
                "rms_db": float(ch.rms_db),
                "ms_since_signal": int(ch.ms_since_signal),
            }
        )

    meta = {
        "version": 1,
        "sample_rate": sr,
        "selected_keys": [str(k) for k in selected_keys],
        "channels": channels_meta,
    }
    meta_path = dest_dir / "meta.json"
    tmp_path = dest_dir / f"meta.{uuid.uuid4().hex[:6]}.tmp"
    try:
        tmp_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp_path, meta_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_snapshot_bundle(src_dir: Path) -> Optional[tuple[CaptureSnapshot, list[str]]]:
    """Load a persisted CaptureSnapshot bundle from src_dir, or None if missing/corrupt."""
    meta_path = src_dir / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or int(meta.get("version", 0)) != 1:
            return None
        sr = int(meta["sample_rate"])
        raw_channels = meta.get("channels")
        if not isinstance(raw_channels, list) or sr <= 0:
            return None
        raw_selected = meta.get("selected_keys", [])
        selected_keys = [str(k) for k in raw_selected] if isinstance(raw_selected, list) else []

        channels: list[ChannelClip] = []
        for item in raw_channels:
            if not isinstance(item, dict):
                return None
            wav_path = src_dir / str(item["file"])
            if not wav_path.is_file():
                return None
            with wave.open(str(wav_path), "rb") as wf:
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                frames = wf.readframes(wf.getnframes())
            if sw != 2 or n_ch < 1:
                return None
            pcm = np.frombuffer(frames, dtype=np.int16)
            if n_ch == 1:
                pcm = np.column_stack((pcm, pcm))
            else:
                pcm = pcm.reshape(-1, n_ch)[:, :2]
            audio_f32 = pcm.astype(np.float32) / 32768.0
            channels.append(
                ChannelClip(
                    key=str(item["key"]),
                    name=str(item["name"]),
                    kind=str(item["kind"]),
                    audio=audio_f32,
                    sample_rate=sr,
                    peak_db=float(item.get("peak_db", -96.0)),
                    rms_db=float(item.get("rms_db", -96.0)),
                    ms_since_signal=int(item.get("ms_since_signal", -1)),
                    mini_peaks=_compute_mini_peaks(audio_f32),
                )
            )
        return CaptureSnapshot(sr, channels), selected_keys
    except Exception as exc:
        _log.warning("Failed to load snapshot bundle from %s: %s", src_dir, exc)
        return None


def delete_snapshot_bundle(src_dir: Path) -> None:
    """Safely remove a persisted snapshot bundle directory."""
    shutil.rmtree(src_dir, ignore_errors=True)


def update_snapshot_selected_keys(src_dir: Path, selected_keys: list[str]) -> bool:
    """Update only selected_keys in src_dir/meta.json atomically without rewriting WAVs."""
    meta_path = src_dir / "meta.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return False
        meta["selected_keys"] = [str(k) for k in selected_keys]
        tmp_path = src_dir / f"meta.{uuid.uuid4().hex[:6]}.tmp"
        try:
            tmp_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            os.replace(tmp_path, meta_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return True
    except Exception as exc:
        _log.warning("Failed to update selected_keys in %s: %s", src_dir, exc)
        return False


def choose_default_channels(channels: list[ChannelClip]) -> list[str]:
    """Pre-check Clean Game+Voice when hidden voice was detected, else detected Game(s), else best non-mic app."""
    if not channels:
        return []
    game_voice = [c.key for c in channels if c.kind == "game_voice" and getattr(c, "auto_select", True)]
    if game_voice:
        return [game_voice[0]]
    games = [c.key for c in channels if c.kind == "game"]
    if games:
        return games
    non_mic = [c for c in channels if c.kind != "mic"]
    if non_mic:
        # Prefer most recent active audio, breaking ties by active RMS energy
        def _rank(c: ChannelClip) -> tuple[int, float, float]:
            recency_bucket = 0 if (0 <= c.ms_since_signal <= 5000) else 1
            return (recency_bucket, -c.rms_db, -c.peak_db)

        best = min(non_mic, key=_rank)
        return [best.key]
    return [channels[0].key]


def choose_fast_clip_channels(channels: list[ChannelClip]) -> list[str]:
    """Pick the single best channel for Fast Clip: active hidden-voice game > active game > active app > system."""
    if not channels:
        return []
    game_voice = [c for c in channels if c.kind == "game_voice" and getattr(c, "auto_select", True)]
    if game_voice:
        return [game_voice[0].key]
    games = [c for c in channels if c.kind == "game"]
    if games:
        best = min(
            games,
            key=lambda c: (0 if 0 <= c.ms_since_signal <= 5000 else 1, -c.rms_db, -c.peak_db),
        )
        return [best.key]
    apps = [
        c
        for c in channels
        if c.kind == "app" and 0 <= c.ms_since_signal <= 5000 and c.rms_db > -60.0
    ]
    if apps:
        best = min(apps, key=lambda c: (-c.rms_db, -c.peak_db))
        return [best.key]
    if any(c.key == "__system__" for c in channels):
        return ["__system__"]
    return choose_default_channels(channels)


def _align_raw_tracks(
    raw_items: list[tuple[str, str, str, np.ndarray, int, int, int, int]],
    max_frames: int,
) -> list[tuple[str, str, str, np.ndarray, int, int]]:
    """Align raw (key, name, kind, audio_f32, sr, end_qpc, qpc_freq, ms_sig) to a common end QPC."""
    if not raw_items:
        return []
    ref_qpc = max(item[5] for item in raw_items)
    aligned: list[tuple[str, str, str, np.ndarray, int, int]] = []
    max_len = 0
    prelim: list[tuple[str, str, str, np.ndarray, int, int]] = []

    for key, name, kind, audio, sr, end_qpc, qpc_freq, ms_sig in raw_items:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.column_stack((arr, arr))
        elif arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]

        # Resample if fallback device had a non-48kHz sample rate
        if sr != CAPTURE_SAMPLE_RATE and len(arr) > 1:
            out_n = max(1, int(round(len(arr) * (CAPTURE_SAMPLE_RATE / float(sr)))))
            x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, out_n, endpoint=False)
            arr = np.column_stack(
                (
                    np.interp(x_new, x_old, arr[:, 0]).astype(np.float32),
                    np.interp(x_new, x_old, arr[:, 1]).astype(np.float32),
                )
            )
            sr = CAPTURE_SAMPLE_RATE

        if end_qpc > 0 and ref_qpc > end_qpc and qpc_freq > 0:
            lag_s = (ref_qpc - end_qpc) / float(qpc_freq)
            max_lag_s = max(1.0, max_frames / float(sr))
            if 0.002 < lag_s < max_lag_s:
                lag_frames = min(max_frames, int(round(lag_s * sr)))
                if lag_frames > 0:
                    pad = np.zeros((lag_frames, CAPTURE_CHANNELS), dtype=np.float32)
                    arr = np.concatenate((arr, pad), axis=0)

        if len(arr) > max_frames:
            arr = arr[-max_frames:]
        max_len = max(max_len, len(arr))
        prelim.append((key, name, kind, arr, sr, ms_sig))

    if max_len == 0:
        return []

    for key, name, kind, arr, sr, ms_sig in prelim:
        if len(arr) < max_len:
            pad_left = np.zeros((max_len - len(arr), CAPTURE_CHANNELS), dtype=np.float32)
            arr = np.concatenate((pad_left, arr), axis=0)
        aligned.append((key, name, kind, arr, sr, ms_sig))
    return aligned


class _AppChannelState:
    __slots__ = ("key", "name", "exe_path", "pids", "kind", "handles", "last_seen_ts", "last_active_ts")

    def __init__(self, key: str, name: str, exe_path: str, pids: list[int], kind: str) -> None:
        self.key = key
        self.name = name
        self.exe_path = exe_path
        self.pids = list(pids)
        self.kind = kind
        self.handles: dict[int, int] = {}  # root_pid -> native handle
        now = time.monotonic()
        self.last_seen_ts = now
        self.last_active_ts = now


class MultiChannelCapture:
    """Per-App Process Loopback + Optional Microphone 30s rolling capture manager.

    - Scans all active Windows render endpoints every ~1.5s.
    - Captures each active app process tree independently of speaker mute/volume/device.
    - Releases inactive/exited app buffers after ~60s to keep RAM/CPU low.
    - Runs a parallel shared-mode 30s Microphone buffer (configurable).
    - Automatically falls back to LoopbackRingBuffer ('All System Audio') if Process Loopback is unavailable.
    """

    def __init__(
        self,
        duration_s: float = 30.0,
        on_status_change: Optional[Callable[[str, str], None]] = None,
        *,
        dll_path: Optional[Path] = None,
        idle_release_s: float = _IDLE_RELEASE_S,
        scan_interval_s: float = _SCAN_INTERVAL_S,
    ) -> None:
        self.duration_s = float(duration_s)
        self._on_status_change = on_status_change
        self._idle_release_s = float(idle_release_s)
        self._scan_interval_s = float(scan_interval_s)

        self._lib = _ProcLoopLib(dll_path)
        self._proc_cache = _ProcessMetaCache()
        self._lock = threading.Lock()
        self._channels: dict[str, _AppChannelState] = {}
        self._mic_ring = MicRingBuffer(duration_s=self.duration_s, lib=self._lib)
        self._fallback_ring = LoopbackRingBuffer(duration_s=self.duration_s, on_status_change=self._on_fallback_status)

        self._rendertap_handle: Optional[int] = None
        self._rendertap_paused: bool = False
        self._dev_console_handle: Optional[int] = None
        self._dev_comms_handle: Optional[int] = None
        self._active_console_id: Optional[str] = None
        self._active_comms_id: Optional[str] = None
        self._on_render_device_changed: Optional[Callable[[], None]] = None
        self._idle_mode: bool = False

        self._stop_event = threading.Event()
        self._scan_thread: Optional[threading.Thread] = None
        self._running = False
        self._use_procloop = False
        self._fallback_active = False
        self._attach_failed = False

        self.state: str = "stopped"
        self.last_error: str = ""
        self.active_apps: list[str] = []
        self.include_discord: bool = True
        self.clean_game_voice: bool = True
        self.capture_mic_buffer: bool = True
        self._mic_device: Optional[str] = None
        self._fallback_device: Optional[str] = None

    def set_status_callback(self, cb: Optional[Callable[[str, str], None]]) -> None:
        self._on_status_change = cb

    def set_render_device_changed_callback(self, cb: Optional[Callable[[], None]]) -> None:
        self._on_render_device_changed = cb

    def set_idle_mode(self, is_idle: bool) -> None:
        """Slow down background session scanning slightly when minimized to tray."""
        self._idle_mode = bool(is_idle)

    def _emit_status(self, state: str, detail: str = "") -> None:
        changed = (state != self.state) or (detail != self.last_error)
        self.state = state
        self.last_error = detail
        if changed and self._on_status_change is not None:
            try:
                self._on_status_change(state, detail)
            except Exception:
                pass

    def _on_fallback_status(self, state: str, detail: str) -> None:
        if self._fallback_active and not self._use_procloop:
            self._emit_status(state, detail)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_reconnecting(self) -> bool:
        return self._fallback_active and not self._use_procloop and self._fallback_ring.is_reconnecting

    @property
    def mode(self) -> str:
        return "procloop" if self._use_procloop else "fallback"

    @property
    def mic_active(self) -> bool:
        return self.capture_mic_buffer and self._mic_ring.is_running

    @property
    def device_name(self) -> str:
        if self._use_procloop:
            return "Per-App Capture (All Outputs)"
        return self._fallback_ring.device_name or "Desktop Audio"

    def set_include_discord(self, enabled: bool) -> None:
        self.include_discord = bool(enabled)
        self._fallback_ring.set_include_discord(self.include_discord)

    def _close_native_device_handles(self) -> None:
        h_con = self._dev_console_handle
        h_com = self._dev_comms_handle
        self._dev_console_handle = None
        self._dev_comms_handle = None
        if h_con:
            self._lib.destroy(h_con)
        if h_com:
            self._lib.destroy(h_com)

    def pause_rendertap(self) -> None:
        """Temporarily close ClipMic's render_ring.bin mapping (e.g. during elevated APO install/upgrade)."""
        self._rendertap_paused = True
        rt = self._rendertap_handle
        self._rendertap_handle = None
        if rt:
            self._lib.rendertap_destroy(rt)

    def resume_rendertap(self) -> None:
        """Re-open ClipMic's render_ring.bin mapping after elevated APO setup finishes."""
        self._rendertap_paused = False
        if self._running and self._use_procloop and self.clean_game_voice and not self._rendertap_handle:
            if self._lib.has_rendertap():
                self._rendertap_handle = self._lib.rendertap_create(self.duration_s)

    def reattach_after_audio_restart(self) -> None:
        """Drop invalidated per-app/device WASAPI handles after Audiosrv restarts and re-attach immediately."""
        if not self._running or not self._use_procloop:
            return
        to_destroy: list[int] = []
        with self._lock:
            for ch in self._channels.values():
                for h in ch.handles.values():
                    to_destroy.append(h)
                ch.handles.clear()
        self._close_native_device_handles()

        def _cleanup_and_rescan() -> None:
            for h in to_destroy:
                try:
                    self._lib.destroy(h)
                except Exception:
                    pass
            try:
                self._scan_once()
            except Exception as exc:
                _log.debug("Post-Audiosrv rescan error: %s", exc)

        threading.Thread(
            target=_cleanup_and_rescan,
            name="ClipMic-AudioRestartReattach",
            daemon=True,
        ).start()

    def _sync_clean_voice_capture(self, has_game: bool) -> None:
        """Keep Tier 1 RenderTap running and open Tier 2 native dual-endpoint loopback lazily only when needed."""
        if not self._running or not self._use_procloop:
            return
        if not self.clean_game_voice:
            self._close_native_device_handles()
            rt = self._rendertap_handle
            self._rendertap_handle = None
            if rt:
                self._lib.rendertap_destroy(rt)
            if self._fallback_active and not self._attach_failed:
                self._fallback_ring.stop()
                self._fallback_active = False
            return

        # Tier 1: ultra-lightweight Pre-Mix Render SFX reader (allocates slot RAM only if Render APO is active)
        if not self._rendertap_paused and not self._rendertap_handle and self._lib.has_rendertap():
            self._rendertap_handle = self._lib.rendertap_create(self.duration_s)

        premix_live = bool(self._rendertap_handle and self._lib.rendertap_active_mask(self._rendertap_handle) != 0)
        cur_con = get_default_render_device_id(0)
        cur_com = get_default_render_device_id(2)
        render_changed = (
            (cur_con and self._active_console_id and cur_con != self._active_console_id)
            or (cur_com and self._active_comms_id and cur_com != self._active_comms_id)
        )
        if cur_con:
            self._active_console_id = cur_con
        if cur_com:
            self._active_comms_id = cur_com
        if render_changed and self._on_render_device_changed is not None:
            try:
                self._on_render_device_changed()
            except Exception:
                pass

        # Tier 2: lazy on-demand native C++ dual-endpoint loopback ONLY while a game is running and Tier 1 is inactive
        need_tier2 = has_game and not premix_live
        if not need_tier2:
            if self._dev_console_handle or self._dev_comms_handle:
                self._close_native_device_handles()
            if self._fallback_active and not self._attach_failed:
                self._fallback_ring.stop()
                self._fallback_active = False
            return

        if self._lib.has_native_device():
            if render_changed:
                self._close_native_device_handles()
            if self._dev_console_handle and not self._lib.is_running(self._dev_console_handle):
                self._lib.destroy(self._dev_console_handle)
                self._dev_console_handle = None
            if self._dev_comms_handle and not self._lib.is_running(self._dev_comms_handle):
                self._lib.destroy(self._dev_comms_handle)
                self._dev_comms_handle = None

            if not self._dev_console_handle:
                h, hr = self._lib.create_device(None, 0, self.duration_s)
                if h:
                    self._dev_console_handle = h
                    _log.info("Native C++ headset loopback started (eConsole, 48000 Hz, 0 GIL callbacks)")
                else:
                    _log.debug("Native eConsole loopback failed (hr=0x%08X)", hr & 0xFFFFFFFF)

            # Dual-endpoint ChatMix headsets (Astro A50, SteelSeries Arctis, Sonar, etc.)
            dual_ep = bool(cur_con and cur_com and cur_com.lower() != cur_con.lower())
            if dual_ep and not self._dev_comms_handle:
                h2, hr2 = self._lib.create_device(None, 2, self.duration_s)
                if h2:
                    self._dev_comms_handle = h2
                    _log.info("Native C++ communications loopback started (dual-endpoint headset, eCommunications)")
                else:
                    _log.debug("Native eCommunications loopback failed (hr=0x%08X)", hr2 & 0xFFFFFFFF)
            elif not dual_ep and self._dev_comms_handle:
                self._lib.destroy(self._dev_comms_handle)
                self._dev_comms_handle = None
        else:
            self._ensure_fallback_started()

    def set_clean_game_voice(self, enabled: bool) -> None:
        """Toggle clean in-game voice capture (Tier 1 Pre-Mix SFX + Tier 2 lazy native loopback)."""
        self.clean_game_voice = bool(enabled)
        if not self._running or not self._use_procloop:
            return
        with self._lock:
            has_game = any(ch.kind == "game" and ch.handles for ch in self._channels.values())
        threading.Thread(
            target=self._sync_clean_voice_capture,
            args=(has_game,),
            name="ClipMic-CleanVoiceSync",
            daemon=True,
        ).start()

    def restart_mic(self) -> None:
        """Immediately restart the microphone ring buffer (e.g., after Audiosrv restart)."""
        if self._running and self.capture_mic_buffer:
            self._restart_mic_async(self._mic_device)

    def set_duration(self, duration_s: float) -> None:
        """Resize all active per-app, microphone, render-tap, and loopback ring buffers on the fly."""
        dur = max(1.0, min(180.0, float(duration_s)))
        with self._lock:
            self.duration_s = dur
            handles = [h for ch in self._channels.values() for h in ch.handles.values()]
        for h in handles:
            self._lib.resize(h, dur)
        if self._dev_console_handle:
            self._lib.resize(self._dev_console_handle, dur)
        if self._dev_comms_handle:
            self._lib.resize(self._dev_comms_handle, dur)
        if self._rendertap_handle:
            self._lib.rendertap_resize(self._rendertap_handle, dur)
        self._mic_ring.set_duration(dur)
        self._fallback_ring.set_duration(dur)
        _log.info("Capture buffer duration updated to %.0fs (%d native channels)", dur, len(handles))

    def set_capture_mic_buffer(self, enabled: bool) -> None:
        self.capture_mic_buffer = bool(enabled)
        if not self._running:
            return
        if self.capture_mic_buffer:
            self._restart_mic_async(self._mic_device)
        else:
            self._mic_ring.stop()

    def set_mic_device(self, device_name: Optional[str]) -> None:
        new_dev = device_name or None
        if new_dev == self._mic_device and (not self.capture_mic_buffer or self._mic_ring.is_running):
            return
        self._mic_device = new_dev
        if self._running and self.capture_mic_buffer:
            self._restart_mic_async(self._mic_device)

    def _restart_mic_async(self, device_name: Optional[str]) -> None:
        def _worker() -> None:
            if self._running and self.capture_mic_buffer:
                # Unified scanner monitors mic health in procloop mode so no extra watchdog thread is spawned
                self._mic_ring.start(device_name, auto_reconnect=(not self._use_procloop))

        threading.Thread(target=_worker, name="ClipMic-MicStart", daemon=True).start()

    def _ensure_fallback_started(self) -> None:
        if self._fallback_active and self._fallback_ring.is_running:
            return
        self._fallback_active = True
        try:
            self._fallback_ring.start(self._fallback_device, auto_reconnect=True)
        except Exception as exc:
            _log.warning("Fallback WASAPI loopback start failed: %s", exc)

    def start(
        self,
        target_device: Optional[str] = None,
        *,
        mic_device: Optional[str] = None,
        capture_mic: bool = True,
        auto_reconnect: bool = True,
        clean_game_voice: bool = True,
    ) -> None:
        self._fallback_device = target_device or None
        self._mic_device = mic_device or None
        self.capture_mic_buffer = bool(capture_mic)
        self.clean_game_voice = bool(clean_game_voice)
        self._attach_failed = False
        self._stop_event.clear()

        self._use_procloop = self._lib.is_supported()
        self._running = True

        if self.capture_mic_buffer:
            self._restart_mic_async(self._mic_device)

        if self._use_procloop:
            self._emit_status("active", "")
            if self.clean_game_voice and self._lib.has_rendertap():
                self._rendertap_handle = self._lib.rendertap_create(self.duration_s)
            t = threading.Thread(target=self._scanner_loop, name="ClipMic-AppScanner", daemon=True)
            self._scan_thread = t
            t.start()
            _log.info(
                "MultiChannelCapture started in Per-App Process Loopback mode (clean_game_voice=%s).",
                self.clean_game_voice,
            )
        else:
            _log.warning(
                "Process Loopback unavailable (hr=0x%08X); falling back to All System Audio loopback.",
                self._lib.last_probe_hr & 0xFFFFFFFF,
            )
            self._fallback_active = True
            self._fallback_ring.start(self._fallback_device, auto_reconnect=auto_reconnect)
            self._emit_status(self._fallback_ring.state, self._fallback_ring.last_error)

    def restart(self, target_device: Optional[str] = None) -> None:
        self._fallback_device = target_device or None
        if self._fallback_active or not self._use_procloop:
            self._fallback_ring.restart(self._fallback_device)

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        t = self._scan_thread
        if t is not None and t is not threading.current_thread() and t.is_alive():
            t.join(timeout=0.4)
        self._scan_thread = None

        with self._lock:
            channels = list(self._channels.values())
            self._channels.clear()
        for ch in channels:
            for h in ch.handles.values():
                self._lib.destroy(h)
            ch.handles.clear()

        self._proc_cache.clear()
        self._mic_ring.stop()
        self._close_native_device_handles()
        rt = self._rendertap_handle
        self._rendertap_handle = None
        if rt:
            self._lib.rendertap_destroy(rt)
        if self._fallback_active:
            self._fallback_ring.stop()
            self._fallback_active = False
        self._emit_status("stopped", "")

    def _scanner_loop(self) -> None:
        # Run first scan immediately on background thread so startup never blocks UI
        while not self._stop_event.is_set():
            try:
                self._scan_once()
            except Exception as exc:
                _log.debug("Session scan error: %s", exc)
            interval = 3.5 if self._idle_mode else self._scan_interval_s
            if self._stop_event.wait(interval):
                break

    def _scan_once(self) -> None:
        if not self._running or not self._use_procloop:
            return
        sessions = enumerate_active_audio_sessions(proc_cache=self._proc_cache)
        fg_fs_pid = _get_foreground_fullscreen_pid()
        now = time.monotonic()
        active_names: list[str] = []
        to_destroy: list[int] = []
        to_create: list[tuple[str, str, int, str]] = []  # (key, name, root_pid, kind)
        attach_failed = False

        # Classify new apps outside the lock so memory_maps() never blocks UI reads
        with self._lock:
            existing_keys = set(self._channels.keys())

        pre_kinds: dict[str, str] = {}
        for sess in sessions:
            if not self._running or self._stop_event.is_set():
                return
            key = sess["key"]
            if not self.include_discord and key == "discord":
                continue
            if key not in existing_keys:
                pre_kinds[key] = detect_channel_kind(
                    sess["name"],
                    sess["exe_path"],
                    sess["pids"] + sess["root_pids"],
                    foreground_fs_pid=fg_fs_pid,
                    proc_cache=self._proc_cache,
                )

        if not self._running or self._stop_event.is_set():
            return

        with self._lock:
            seen_keys: set[str] = set()
            for sess in sessions:
                key = sess["key"]
                name = sess["name"]
                if not self.include_discord and key == "discord":
                    continue
                seen_keys.add(key)
                active_names.append(name)

                ch = self._channels.get(key)
                if ch is None:
                    kind = pre_kinds.get(key, "app")
                    ch = _AppChannelState(key, name, sess["exe_path"], sess["pids"], kind)
                    self._channels[key] = ch
                else:
                    ch.last_seen_ts = now
                    ch.last_active_ts = now
                    ch.pids = list(sess["pids"])
                    if sess["exe_path"] and not ch.exe_path:
                        ch.exe_path = sess["exe_path"]
                    if ch.kind != "game" and fg_fs_pid is not None and (
                        fg_fs_pid in sess["pids"] or fg_fs_pid in sess["root_pids"]
                    ):
                        ch.kind = detect_channel_kind(
                            ch.name,
                            ch.exe_path,
                            sess["pids"] + sess["root_pids"],
                            foreground_fs_pid=fg_fs_pid,
                            check_modules=False,
                            proc_cache=self._proc_cache,
                        )

                for rpid in list(ch.handles.keys()):
                    h = ch.handles[rpid]
                    if not self._lib.is_running(h) or not self._proc_cache.pid_alive(rpid):
                        to_destroy.append(ch.handles.pop(rpid))

                for rpid in sess["root_pids"]:
                    if rpid not in ch.handles:
                        to_create.append((key, name, rpid, ch.kind))

            for key in list(self._channels.keys()):
                ch = self._channels[key]
                if key in seen_keys:
                    continue
                for rpid in list(ch.handles.keys()):
                    h = ch.handles[rpid]
                    if not self._lib.is_running(h) or not self._proc_cache.pid_alive(rpid):
                        to_destroy.append(ch.handles.pop(rpid))
                    else:
                        ms_sig = self._lib.ms_since_signal(h)
                        if 0 <= ms_sig < int(self._idle_release_s * 1000):
                            ch.last_active_ts = max(ch.last_active_ts, now - (ms_sig / 1000.0))

                if not ch.handles and (now - ch.last_seen_ts) >= self._idle_release_s:
                    del self._channels[key]
                elif (now - ch.last_active_ts) >= self._idle_release_s and (now - ch.last_seen_ts) >= self._idle_release_s:
                    for h in ch.handles.values():
                        to_destroy.append(h)
                    ch.handles.clear()
                    del self._channels[key]

            self.active_apps = active_names

        # Create/destroy native process-loopback handles completely outside self._lock
        created_handles: list[tuple[str, int, int]] = []
        for key, name, rpid, kind in to_create:
            if not self._running or self._stop_event.is_set():
                break
            handle, hr = self._lib.create(rpid, self.duration_s)
            if handle:
                created_handles.append((key, rpid, handle))
                _log.info("Attached process loopback: %s (root_pid=%d, kind=%s)", name, rpid, kind)
            else:
                _log.warning("Process loopback attach failed for %s (pid=%d, hr=0x%08X)", name, rpid, hr & 0xFFFFFFFF)
                attach_failed = True

        if created_handles:
            with self._lock:
                for key, rpid, handle in created_handles:
                    ch = self._channels.get(key)
                    if not self._running or ch is None or rpid in ch.handles:
                        to_destroy.append(handle)
                    else:
                        ch.handles[rpid] = handle

        for h in to_destroy:
            self._lib.destroy(h)

        if attach_failed:
            self._attach_failed = True
            self._ensure_fallback_started()

        # Unified health checks (0 extra polling watchdog threads!)
        with self._lock:
            has_game = any(ch.kind == "game" and ch.handles for ch in self._channels.values())
        self._sync_clean_voice_capture(has_game)
        if self.capture_mic_buffer:
            self._mic_ring.check_health_and_reconnect()

    def refresh_active_sessions(self) -> list[str]:
        if self._use_procloop:
            with self._lock:
                return list(self.active_apps)
        return self._fallback_ring.refresh_active_sessions()

    def is_receiving_audio(self) -> bool:
        if not self._running:
            return False
        if self._use_procloop:
            with self._lock:
                for ch in self._channels.values():
                    for h in ch.handles.values():
                        ms = self._lib.ms_since_signal(h)
                        if 0 <= ms < 1800:
                            return True
            if self.mic_active:
                ms = self._mic_ring.ms_since_signal()
                if 0 <= ms < 1800:
                    return True
            return False
        return self._fallback_ring.is_receiving_audio()

    def snapshot_channels(self) -> CaptureSnapshot:
        """Freeze a time-aligned 30s snapshot of all audible app channels + optional Microphone."""
        max_frames = max(CAPTURE_SAMPLE_RATE, int(round(self.duration_s * CAPTURE_SAMPLE_RATE)))
        raw_items: list[tuple[str, str, str, np.ndarray, int, int, int, int]] = []
        fg_fs_pid = _get_foreground_fullscreen_pid()

        # 1. Per-app process loopback channels
        if self._use_procloop:
            with self._lock:
                chan_list = [
                    (ch.key, ch.name, ch.kind, ch.exe_path, list(ch.pids), list(ch.handles.values()))
                    for ch in self._channels.values()
                    if ch.handles
                ]
            for key, name, kind, exe_path, pids, handles in chan_list:
                if not self.include_discord and key == "discord":
                    continue
                # Refresh game detection right at F9 snapshot in case user alt-tabbed into a game
                if kind != "game" and fg_fs_pid is not None and fg_fs_pid in pids:
                    kind = detect_channel_kind(name, exe_path, pids, foreground_fs_pid=fg_fs_pid, check_modules=False)

                if len(handles) == 1:
                    audio, sr, end_qpc, qpc_freq = self._lib.snapshot(handles[0], max_frames)
                    ms_sig = self._lib.ms_since_signal(handles[0])
                else:
                    # Merge multiple disjoint root trees for the same app name
                    sub_snaps = []
                    ms_sig = -1
                    for h in handles:
                        a, s, eq, qf = self._lib.snapshot(h, max_frames)
                        if a.size > 0:
                            sub_snaps.append((a, s, eq, qf))
                        ms = self._lib.ms_since_signal(h)
                        if ms >= 0 and (ms_sig < 0 or ms < ms_sig):
                            ms_sig = ms
                    if not sub_snaps:
                        continue
                    sr = sub_snaps[0][1]
                    qpc_freq = sub_snaps[0][3]
                    end_qpc = max(x[2] for x in sub_snaps)
                    mlen = max(len(x[0]) for x in sub_snaps)
                    merged = np.zeros((mlen, CAPTURE_CHANNELS), dtype=np.float32)
                    for a, _s, _eq, _qf in sub_snaps:
                        merged[mlen - len(a):] += a
                    audio = merged

                if audio.size > 0:
                    raw_items.append((key, name, kind, audio, sr, end_qpc, qpc_freq, ms_sig))

        # 2. Tier 1 Pre-Mix Render SFX slots + Tier 2 Native Dual-Endpoint / Fallback Loopback
        premix_slot_keys: dict[str, int] = {}
        if self._use_procloop and self.clean_game_voice and self._rendertap_handle:
            mask = self._lib.rendertap_active_mask(self._rendertap_handle)
            for s_idx in range(16):
                if not (mask & (1 << s_idx)):
                    continue
                s_audio, s_mode, s_sr, s_qpc, s_freq, s_ms = self._lib.rendertap_snapshot_slot(
                    self._rendertap_handle, s_idx, max_frames
                )
                if s_audio.size > 0:
                    skey = f"__premix_{s_idx}__"
                    premix_slot_keys[skey] = s_mode
                    raw_items.append((skey, skey, "premix", s_audio, s_sr, s_qpc, s_freq, s_ms))

        # Tier 2 native C++ headset loopback (eConsole + optional eCommunications on dual-endpoint headsets)
        if self._use_procloop and self.clean_game_voice and not premix_slot_keys:
            if self._dev_console_handle:
                d_a, d_sr, d_qpc, d_freq = self._lib.snapshot(self._dev_console_handle, max_frames)
                if d_a.size > 0:
                    raw_items.append(
                        (
                            "__system__",
                            "All System Audio",
                            "system",
                            d_a,
                            d_sr,
                            d_qpc,
                            d_freq,
                            self._lib.ms_since_signal(self._dev_console_handle),
                        )
                    )
            if self._dev_comms_handle:
                c_a, c_sr, c_qpc, c_freq = self._lib.snapshot(self._dev_comms_handle, max_frames)
                if c_a.size > 0:
                    raw_items.append(
                        (
                            "__system_comms__",
                            "Communications Audio",
                            "system",
                            c_a,
                            c_sr,
                            c_qpc,
                            c_freq,
                            self._lib.ms_since_signal(self._dev_comms_handle),
                        )
                    )

        # Legacy Python fallback ring (used only when procloop unavailable or native device handle unavailable)
        if self._fallback_active and (
            not self._use_procloop or not raw_items or (self.clean_game_voice and not premix_slot_keys and not self._dev_console_handle)
        ):
            fb_i16, fb_sr, fb_qpc, fb_freq = self._fallback_ring.snapshot_with_qpc()
            if fb_i16.size > 0:
                fb_f32 = fb_i16.astype(np.float32)
                fb_f32 *= np.float32(1.0 / 32768.0)
                if fb_f32.ndim == 1:
                    fb_f32 = np.column_stack((fb_f32, fb_f32))
                elif fb_f32.shape[1] == 1:
                    fb_f32 = np.repeat(fb_f32, 2, axis=1)
                raw_items.append(
                    (
                        "__system__",
                        "All System Audio",
                        "system",
                        fb_f32,
                        int(fb_sr),
                        fb_qpc,
                        fb_freq,
                        0 if self._fallback_ring.is_receiving_audio() else 5000,
                    )
                )

        # 3. Optional Microphone 30s channel
        if self.capture_mic_buffer and self._mic_ring.is_running:
            mic_f32, mic_sr, mic_qpc, mic_freq = self._mic_ring.snapshot()
            if mic_f32.size > 0:
                raw_items.append(
                    (
                        "__mic__",
                        "Microphone",
                        "mic",
                        mic_f32,
                        mic_sr,
                        mic_qpc,
                        mic_freq,
                        self._mic_ring.ms_since_signal(),
                    )
                )

        # 4. Time-align all snapshots and auto-hide silent channels
        aligned = _align_raw_tracks(raw_items, max_frames)
        audible_channels: list[ChannelClip] = []
        premix_aligned: list[tuple[int, np.ndarray, int]] = []
        for key, name, kind, audio, sr, ms_sig in aligned:
            if kind == "premix":
                ok, _pk, _rms = is_channel_audible(audio, "game", sr)
                if ok:
                    premix_aligned.append((premix_slot_keys.get(key, 0), audio, ms_sig))
                continue
            ok, peak_db, rms_db = is_channel_audible(audio, kind, sr)
            if not ok:
                continue
            audible_channels.append(
                ChannelClip(
                    key=key,
                    name=name,
                    kind=kind,
                    audio=audio,
                    sample_rate=sr,
                    peak_db=peak_db,
                    rms_db=rms_db,
                    ms_since_signal=ms_sig,
                    mini_peaks=_compute_mini_peaks(audio, bins=120),
                )
            )

        # 5. Synthesize clean "<Game> + Voice" channel (Tier 1 Pre-Mix 0.000% Discord, else Tier 2 Native Loopback)
        has_hidden_voice = False
        if self._use_procloop:
            sys_ch = next((c for c in audible_channels if c.key == "__system__"), None)
            comms_ch = next((c for c in audible_channels if c.key == "__system_comms__"), None)
            game_chs = [c for c in audible_channels if c.kind == "game"]
            app_chs = [c for c in audible_channels if c.kind == "app"]
            non_sys = [c for c in audible_channels if c.key not in ("__system__", "__system_comms__")]

            if self.clean_game_voice and game_chs:
                primary_game = max(game_chs, key=lambda c: (0 if 0 <= c.ms_since_signal <= 5000 else -1, c.rms_db))
                clean_audio: Optional[np.ndarray] = None
                c_ms = primary_game.ms_since_signal

                if premix_aligned:
                    # Tier 1: Pre-Mix Render SFX — 0.000% Discord, zero subtraction artifacts!
                    clean_audio, has_hidden_voice = isolate_premix_game_voice(
                        [(m, a) for m, a, _ms in premix_aligned],
                        [primary_game.audio] + [c.audio for c in game_chs if c is not primary_game],
                        [c.audio for c in app_chs],
                        CAPTURE_SAMPLE_RATE,
                    )
                elif sys_ch is not None or comms_ch is not None:
                    # Tier 2: Zero-Admin Native Dual-Endpoint Loopback + Two-Stage Subtraction
                    app_audios = [c.audio for c in app_chs]
                    game_audios = [c.audio for c in game_chs]
                    if comms_ch is not None and sys_ch is not None:
                        # Dual-endpoint ChatMix headset (Astro/Arctis/Sonar): clean voice lives on comms_ch!
                        clean_comms, has_comms_vc = extract_clean_game_voice(
                            comms_ch.audio, app_audios, [], CAPTURE_SAMPLE_RATE
                        )
                        clean_main, has_main_vc = extract_clean_game_voice(
                            sys_ch.audio, app_audios, game_audios, CAPTURE_SAMPLE_RATE
                        )
                        has_hidden_voice = has_comms_vc or has_main_vc
                        if has_comms_vc:
                            clean_audio = np.clip(clean_main + clean_comms, -1.0, 1.0)
                        else:
                            clean_audio = clean_main
                        c_ms = min(m for m in (sys_ch.ms_since_signal, comms_ch.ms_since_signal, primary_game.ms_since_signal) if m >= 0) if any(m >= 0 for m in (sys_ch.ms_since_signal, comms_ch.ms_since_signal, primary_game.ms_since_signal)) else -1
                    else:
                        base_ch = sys_ch if sys_ch is not None else comms_ch
                        assert base_ch is not None
                        clean_audio, has_hidden_voice = extract_clean_game_voice(
                            base_ch.audio, app_audios, game_audios, CAPTURE_SAMPLE_RATE
                        )
                        if base_ch.ms_since_signal >= 0 and primary_game.ms_since_signal >= 0:
                            c_ms = min(base_ch.ms_since_signal, primary_game.ms_since_signal)
                        else:
                            c_ms = max(base_ch.ms_since_signal, primary_game.ms_since_signal)

                if clean_audio is not None:
                    c_ok, c_peak, c_rms = is_channel_audible(clean_audio, "game", CAPTURE_SAMPLE_RATE)
                    if c_ok:
                        audible_channels.append(
                            ChannelClip(
                                key="__game_clean__",
                                name=f"{primary_game.name} + Voice",
                                kind="game_voice",
                                audio=clean_audio,
                                sample_rate=CAPTURE_SAMPLE_RATE,
                                peak_db=c_peak,
                                rms_db=c_rms,
                                ms_since_signal=c_ms,
                                mini_peaks=_compute_mini_peaks(clean_audio, bins=120),
                                auto_select=has_hidden_voice,
                            )
                        )
            if (sys_ch is not None or comms_ch is not None) and non_sys:
                audible_channels = [c for c in audible_channels if c.key not in ("__system__", "__system_comms__")]

        # Sort neatly: put Game+Voice on top when hidden voice was detected; otherwise pure Game first
        if has_hidden_voice:
            order = {"game_voice": 0, "game": 1, "app": 2, "system": 3, "mic": 4}
        else:
            order = {"game": 0, "game_voice": 1, "app": 2, "system": 3, "mic": 4}
        audible_channels.sort(key=lambda c: (order.get(c.kind, 3), -c.rms_db, c.name.lower()))
        return CaptureSnapshot(CAPTURE_SAMPLE_RATE, audible_channels)

    def snapshot(self) -> tuple[np.ndarray, int]:
        """Backward-compatible single-array snapshot mixing default selected channels."""
        snap = self.snapshot_channels()
        if snap.is_empty:
            return np.zeros((0, CAPTURE_CHANNELS), dtype=np.int16), CAPTURE_SAMPLE_RATE
        try:
            return snap.mix(snap.default_selected_keys())
        finally:
            snap.release()
