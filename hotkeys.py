from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import logging
import os
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import paths

_log = logging.getLogger("clipmic.hotkeys")

MIN_BUFFER_SECONDS = 5
MAX_BUFFER_SECONDS = 180
DEFAULT_BUFFER_SECONDS = 30

MIN_FAST_CLIP_SECONDS = 2
MAX_FAST_CLIP_SECONDS = 60
DEFAULT_FAST_CLIP_SECONDS = 10

DEFAULT_CONFIG = {
    "capture_hotkey": "F9",
    "stop_hotkey": "F10",
    "fast_clip_hotkey": "F8",
    "fast_clip_seconds": DEFAULT_FAST_CLIP_SECONDS,
    "fast_clip_effect": "normal",
    "monitor_enabled": True,
    "monitor_volume": 0.85,
    "mic_volume": 1.0,
    "mic_device": None,
    "include_discord": True,
    "clean_game_voice": True,
    "loopback_device": None,
    "minimize_to_tray": True,
    "buffer_seconds": DEFAULT_BUFFER_SECONDS,
    "bg_mute_percent": 0,
    "language": "en",
    "ai_voice_hotkey": "F7",
    "ai_voice_mode": "rvc",
    "ai_voice_preset": "auto",
    "ai_voice_pitch": 0,
    "ai_voice_vad_threshold": 0.45,
    "ai_voice_index_rate": 0.5,
    "ai_voice_f0_method": "fcpe",
    "ai_voice_diffusion_steps": 6,
    "ai_voice_monitor": False,
    "ai_voice_monitor_volume": 0.85,
    "ai_voice_selected_rvc": "",
    "ai_voice_selected_clone": "",
}

VALID_LANGUAGES = ("en", "ar")
VALID_AI_VOICE_MODES = ("rvc", "clone")
VALID_AI_VOICE_PRESETS = ("auto", "low_vram", "balanced", "high")
VALID_AI_F0_METHODS = ("fcpe", "rmvpe")


def normalize_language(value: object) -> str:
    """Return a valid language code ('en' or 'ar'), defaulting to 'en'."""
    if isinstance(value, str):
        code = value.strip().lower()
        if code in VALID_LANGUAGES:
            return code
    return "en"


def clamp_buffer_seconds(value: object) -> int:
    """Validate and clamp capture ring buffer duration to [5, 180] seconds."""
    try:
        secs = int(round(float(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_BUFFER_SECONDS
    return max(MIN_BUFFER_SECONDS, min(MAX_BUFFER_SECONDS, secs))


def clamp_fast_clip_seconds(val: object) -> int:
    """Validate and clamp fast clip duration to [2, 60] seconds."""
    try:
        secs = int(round(float(val)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_FAST_CLIP_SECONDS
    return max(MIN_FAST_CLIP_SECONDS, min(MAX_FAST_CLIP_SECONDS, secs))


def clamp_bg_mute_percent(val: object) -> int:
    """Validate and clamp background mute/duck level to [0, 99] percent (0 = full mute)."""
    try:
        pct = int(round(float(val)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    return max(0, min(99, pct))


def normalize_ai_voice_mode(val: object) -> str:
    """Return a valid AI voice mode ('rvc' or 'clone'), defaulting to 'rvc'."""
    if isinstance(val, str):
        mode = val.strip().lower()
        if mode in VALID_AI_VOICE_MODES:
            return mode
    return "rvc"


def normalize_ai_voice_preset(val: object) -> str:
    """Return a valid AI quality preset, defaulting to 'auto'."""
    if isinstance(val, str):
        preset = val.strip().lower()
        if preset in VALID_AI_VOICE_PRESETS:
            return preset
    return "auto"


def normalize_ai_f0_method(val: object) -> str:
    """Return a valid F0 pitch extraction method ('fcpe' or 'rmvpe'), defaulting to 'fcpe'."""
    if isinstance(val, str):
        method = val.strip().lower()
        if method in VALID_AI_F0_METHODS:
            return method
    return "fcpe"


def clamp_ai_pitch(val: object) -> int:
    """Validate and clamp AI voice pitch shift to [-12, +12] semitones."""
    try:
        semitones = int(round(float(val)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    return max(-12, min(12, semitones))


def clamp_ai_vad_threshold(val: object) -> float:
    """Validate and clamp AI voice VAD threshold to [0.1, 0.9]."""
    try:
        threshold = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.45
    return max(0.1, min(0.9, threshold))


def clamp_ai_index_rate(val: object) -> float:
    """Validate and clamp AI voice index blend rate to [0.0, 1.0]."""
    try:
        rate = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.5
    return max(0.0, min(1.0, rate))


def clamp_ai_diffusion_steps(val: object) -> int:
    """Validate and clamp AI voice diffusion steps to [4, 12]."""
    try:
        steps = int(round(float(val)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 6
    return max(4, min(12, steps))


def _normalize_ai_fields(cfg: dict) -> None:
    """Apply validation/clamping to the AI voice config keys in-place."""
    cfg["ai_voice_mode"] = normalize_ai_voice_mode(cfg.get("ai_voice_mode", "rvc"))
    cfg["ai_voice_preset"] = normalize_ai_voice_preset(cfg.get("ai_voice_preset", "auto"))
    cfg["ai_voice_pitch"] = clamp_ai_pitch(cfg.get("ai_voice_pitch", 0))
    cfg["ai_voice_vad_threshold"] = clamp_ai_vad_threshold(cfg.get("ai_voice_vad_threshold", 0.45))
    cfg["ai_voice_index_rate"] = clamp_ai_index_rate(cfg.get("ai_voice_index_rate", 0.5))
    cfg["ai_voice_f0_method"] = normalize_ai_f0_method(cfg.get("ai_voice_f0_method", "fcpe"))
    cfg["ai_voice_diffusion_steps"] = clamp_ai_diffusion_steps(
        cfg.get("ai_voice_diffusion_steps", 6)
    )
    cfg["ai_voice_monitor"] = bool(cfg.get("ai_voice_monitor", False))
    try:
        monitor_vol = float(cfg.get("ai_voice_monitor_volume", 0.85))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        monitor_vol = 0.85
    cfg["ai_voice_monitor_volume"] = max(0.0, min(1.0, monitor_vol))
    if not isinstance(cfg.get("ai_voice_hotkey"), str):
        cfg["ai_voice_hotkey"] = DEFAULT_CONFIG["ai_voice_hotkey"]
    for key in ("ai_voice_selected_rvc", "ai_voice_selected_clone"):
        if not isinstance(cfg.get(key), str):
            cfg[key] = ""

# Win32 RegisterHotKey constants
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
WM_APP_RELOAD = 0x8001

_SPECIAL_VK: dict[str, int] = {
    **{f"F{i}": 0x6F + i for i in range(1, 25)},
    **{f"NUMPAD{i}": 0x60 + i for i in range(10)},
    "SPACE": 0x20,
    "TAB": 0x09,
    "ENTER": 0x0D,
    "RETURN": 0x0D,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "BACKSPACE": 0x08,
    "DELETE": 0x2E,
    "DEL": 0x2E,
    "INSERT": 0x2D,
    "INS": 0x2D,
    "HOME": 0x24,
    "END": 0x23,
    "PAGEUP": 0x21,
    "PAGEDOWN": 0x22,
    "UP": 0x26,
    "DOWN": 0x28,
    "LEFT": 0x25,
    "RIGHT": 0x27,
    "PAUSE": 0x13,
    "CAPSLOCK": 0x14,
    "MINUS": 0xBD,
    "-": 0xBD,
    "EQUAL": 0xBB,
    "=": 0xBB,
    "[": 0xDB,
    "]": 0xDD,
    ";": 0xBA,
    "'": 0xDE,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
    "\\": 0xDC,
    "`": 0xC0,
}


@dataclass
class ClipEntry:
    id: str
    name: str
    file: str
    hotkey: str = ""
    preset: str = "Normal"
    duration: float = 0.0
    source_dir: str = ""
    selected_keys: list[str] = field(default_factory=list)
    trim_start: float = 0.0
    trim_end: float = 0.0
    effect_id: str = "normal"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def resolve_clip_path(file_field: str) -> Path:
    """Resolve a clip's relative or absolute file path against user_data_dir()."""
    p = Path(file_field)
    if p.is_absolute():
        return p
    return paths.user_data_dir() / p


def load_config(path: Optional[Path] = None) -> dict:
    target = path or paths.config_path()
    cfg = dict(DEFAULT_CONFIG)
    if target.is_file():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg.update(data)
            else:
                _log.warning("Ignoring malformed config file (not a JSON object): %s", target)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            _log.warning("Could not parse config file %s (%s); using defaults.", target, exc)
    cfg["buffer_seconds"] = clamp_buffer_seconds(cfg.get("buffer_seconds", DEFAULT_BUFFER_SECONDS))
    cfg["fast_clip_seconds"] = clamp_fast_clip_seconds(
        cfg.get("fast_clip_seconds", DEFAULT_FAST_CLIP_SECONDS)
    )
    if not isinstance(cfg.get("fast_clip_hotkey"), str):
        cfg["fast_clip_hotkey"] = DEFAULT_CONFIG["fast_clip_hotkey"]
    if not isinstance(cfg.get("fast_clip_effect"), str) or not cfg["fast_clip_effect"].strip():
        cfg["fast_clip_effect"] = "normal"
    cfg["bg_mute_percent"] = clamp_bg_mute_percent(cfg.get("bg_mute_percent", 0))
    cfg["clean_game_voice"] = bool(cfg.get("clean_game_voice", True))
    cfg["language"] = normalize_language(cfg.get("language", "en"))
    _normalize_ai_fields(cfg)
    return cfg


def save_config(cfg: dict, path: Optional[Path] = None) -> None:
    target = path or paths.config_path()
    out = dict(cfg)
    out["buffer_seconds"] = clamp_buffer_seconds(out.get("buffer_seconds", DEFAULT_BUFFER_SECONDS))
    out["fast_clip_seconds"] = clamp_fast_clip_seconds(
        out.get("fast_clip_seconds", DEFAULT_FAST_CLIP_SECONDS)
    )
    if not isinstance(out.get("fast_clip_hotkey"), str):
        out["fast_clip_hotkey"] = DEFAULT_CONFIG["fast_clip_hotkey"]
    if not isinstance(out.get("fast_clip_effect"), str) or not out["fast_clip_effect"].strip():
        out["fast_clip_effect"] = "normal"
    out["bg_mute_percent"] = clamp_bg_mute_percent(out.get("bg_mute_percent", 0))
    out["clean_game_voice"] = bool(out.get("clean_game_voice", True))
    out["language"] = normalize_language(out.get("language", "en"))
    _normalize_ai_fields(out)
    _atomic_write_text(target, json.dumps(out, indent=2))


def load_clips(path: Optional[Path] = None) -> list[ClipEntry]:
    target = path or paths.clips_json_path()
    paths.clips_dir().mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        return []
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            _log.warning("Corrupt clips file (expected JSON list): %s", target)
            return []
        clips: list[ClipEntry] = []
        for item in raw:
            if not isinstance(item, dict) or "file" not in item or "name" not in item:
                continue
            try:
                dur = float(item.get("duration", 0.0))
            except (TypeError, ValueError):
                dur = 0.0
            try:
                trim_start = float(item.get("trim_start", 0.0))
            except (TypeError, ValueError):
                trim_start = 0.0
            try:
                trim_end = float(item.get("trim_end", 0.0))
            except (TypeError, ValueError):
                trim_end = 0.0
            raw_keys = item.get("selected_keys", [])
            selected_keys = [str(k) for k in raw_keys] if isinstance(raw_keys, list) else []
            clips.append(
                ClipEntry(
                    id=str(item.get("id") or uuid.uuid4().hex[:8]),
                    name=str(item["name"]),
                    file=str(item["file"]),
                    hotkey=str(item.get("hotkey", "") or ""),
                    preset=str(item.get("preset", "Normal") or "Normal"),
                    duration=dur,
                    source_dir=str(item.get("source_dir", "") or ""),
                    selected_keys=selected_keys,
                    trim_start=trim_start,
                    trim_end=trim_end,
                    effect_id=str(item.get("effect_id", "normal") or "normal"),
                )
            )
        return clips
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        _log.warning("Corrupt clips file %s (%s); recovering with empty list.", target, exc)
        try:
            bak = target.with_suffix(".json.corrupt")
            if not bak.exists():
                target.replace(bak)
        except OSError:
            pass
        return []


def save_clips(clips: list[ClipEntry], path: Optional[Path] = None) -> None:
    target = path or paths.clips_json_path()
    paths.clips_dir().mkdir(parents=True, exist_ok=True)
    _atomic_write_text(target, json.dumps([asdict(c) for c in clips], indent=2))


def parse_hotkey(hotkey_str: str) -> tuple[int, int] | None:
    """Parse a hotkey string like 'Ctrl+Shift+F9' into (win32_mods, vk_code)."""
    text = (hotkey_str or "").strip()
    if not text:
        return None
    parts = [p.strip().upper() for p in text.split("+") if p.strip()]
    if not parts:
        return None

    mods = MOD_NOREPEAT
    vk = None
    for part in parts:
        if part in ("CTRL", "CONTROL"):
            mods |= MOD_CONTROL
        elif part == "ALT":
            mods |= MOD_ALT
        elif part == "SHIFT":
            mods |= MOD_SHIFT
        elif part in ("WIN", "SUPER", "META"):
            mods |= MOD_WIN
        else:
            if part in _SPECIAL_VK:
                vk = _SPECIAL_VK[part]
            elif len(part) == 1 and ("A" <= part <= "Z" or "0" <= part <= "9"):
                vk = ord(part)
            else:
                return None
    if vk is None:
        return None
    return mods, vk


class HotkeyManager:
    """Thread-safe Windows global hotkey manager using Win32 RegisterHotKey."""

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32
        self._kernel32 = ctypes.windll.kernel32
        self._lock = threading.Lock()
        self._bindings: dict[str, tuple[str, Callable[[], None]]] = {}
        self._id_to_cb: dict[int, Callable[[], None]] = {}
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._reload_done = threading.Event()
        self._thread: threading.Thread | None = None
        self._failed: list[str] = []

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="ClipMicHotkeys", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)

    def stop(self) -> None:
        tid = self._thread_id
        if tid:
            self._user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread_id = None

    def set_bindings(self, bindings: dict[str, tuple[str, Callable[[], None]]]) -> list[str]:
        """Replace all registered hotkeys. Returns list of hotkey strings that failed to register."""
        with self._lock:
            self._bindings = dict(bindings)
            self._failed = []
        if not (self._thread and self._thread.is_alive()):
            self.start()
        elif self._thread_id:
            self._reload_done.clear()
            self._user32.PostThreadMessageW(self._thread_id, WM_APP_RELOAD, 0, 0)
            self._reload_done.wait(timeout=1.0)
        with self._lock:
            return list(self._failed)

    def _apply_bindings(self) -> None:
        for hk_id in list(self._id_to_cb.keys()):
            self._user32.UnregisterHotKey(None, hk_id)
        self._id_to_cb.clear()

        with self._lock:
            items = list(self._bindings.items())
            failed: list[str] = []

        next_id = 1
        for _name, (hk_str, cb) in items:
            parsed = parse_hotkey(hk_str)
            if not parsed:
                if hk_str.strip():
                    failed.append(hk_str)
                continue
            mods, vk = parsed
            if self._user32.RegisterHotKey(None, next_id, mods, vk):
                self._id_to_cb[next_id] = cb
                next_id += 1
            else:
                failed.append(hk_str)

        with self._lock:
            self._failed = failed
        self._reload_done.set()

    def _run(self) -> None:
        self._thread_id = self._kernel32.GetCurrentThreadId()
        msg = wt.MSG()
        # Force message queue creation before signaling ready
        self._user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
        self._apply_bindings()
        self._ready.set()

        while self._user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_APP_RELOAD:
                self._apply_bindings()
            elif msg.message == WM_HOTKEY:
                cb = self._id_to_cb.get(int(msg.wParam))
                if cb:
                    try:
                        cb()
                    except Exception:
                        pass

        for hk_id in list(self._id_to_cb.keys()):
            self._user32.UnregisterHotKey(None, hk_id)
        self._id_to_cb.clear()
