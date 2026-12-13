"""ClipMic Live AI Voice Changer UI (Dual-Mode: Pro Voices + Instant Clone).

This module is deliberately **GUI-only and ML-free**: it never imports ``torch`` /
``onnxruntime``. All heavy work happens in the isolated worker subprocess that is
supervised by :mod:`ai_voice_client`, while :mod:`ai_runtime` handles the 1-click
AI pack provisioning and the voice library on disk.

Public widget
-------------
:class:`VoiceChangerWidget` — the dedicated "Live Voice AI" page. It is embedded
by :class:`ui.MainWindow` inside a ``QStackedWidget`` next to the classic
soundboard view, and it is intentionally self-contained so the rest of ClipMic
only needs three small hooks (APO status refresh, clip list refresh, shutdown).
"""

from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import ai_runtime
import paths
from ai_voice_client import AiVoiceClient
from hotkeys import ClipEntry, resolve_clip_path
from i18n import get_lang, is_rtl, ltr, t

_log = logging.getLogger("clipmic.voice_changer_ui")

_AUDIO_EXTS = (
    ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".wma",
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".wmv", ".m4v", ".flv", ".ts",
)
_RVC_EXTS = (".pth", ".zip")

_GREEN = "#65d692"
_GREEN_DIM = "#2a4735"
_AMBER = "#fbbf24"
_TEXT = "#f2f3f5"
_MUTED = "#848a94"
_MONO_FONT = '"IBM Plex Mono", "Cascadia Mono", Consolas, monospace'

_PRESET_KEYS = {
    "auto": "ai.preset_auto",
    "low_vram": "ai.preset_low",
    "balanced": "ai.preset_balanced",
    "high": "ai.preset_high",
}

_STAGE_KEYS = {
    "uv": "ai.stage_uv",
    "preparing": "ai.stage_preparing",
    "venv": "ai.stage_venv",
    "torch": "ai.stage_torch",
    "packages": "ai.stage_packages",
    "models": "ai.stage_models",
    "verify": "ai.stage_verify",
    "finalizing": "ai.stage_finalizing",
    "done": "ai.stage_done",
}


# --------------------------------------------------------------------------------------
# Small helpers (ui.py owns the shared theme; import lazily to avoid a circular import)
# --------------------------------------------------------------------------------------
def _align() -> Qt.AlignmentFlag:
    return Qt.AlignmentFlag.AlignRight if is_rtl() else Qt.AlignmentFlag.AlignLeft


def _icon(name: str, color: str = _TEXT, size: int = 14) -> QIcon:
    from ui import _svg_icon

    return _svg_icon(name, color, size)


def live_dot_icon(color: str, size: int = 8) -> QIcon:
    """Tiny filled circle used as a live-state dot inside a button (shared with ui.py)."""
    dpr = 2.0
    px = max(2, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(0, 0, size, size)
    painter.end()
    return QIcon(pm)


def _muted_label(text: str = "", size: int = 11, mono: bool = False) -> QLabel:
    lbl = QLabel(text)
    family = f"font-family: {_MONO_FONT};" if mono else ""
    lbl.setStyleSheet(f"color: {_MUTED}; {family} font-size: {size}px;")
    return lbl


def _preset_label(preset: str) -> str:
    return t(_PRESET_KEYS.get(str(preset or "auto"), "ai.preset_auto"))


# --------------------------------------------------------------------------------------
# Background workers (GPU probe, AI pack install/uninstall, voice import, live start)
# --------------------------------------------------------------------------------------
class _GpuDetectWorker(QThread):
    """Probe NVML / nvidia-smi / WMI off the GUI thread (never raises)."""

    detected = Signal(object)

    def run(self) -> None:  # pragma: no cover - hardware dependent
        try:
            info = ai_runtime.detect_gpu()
        except Exception as exc:
            _log.debug("GPU detection failed: %s", exc)
            info = None
        self.detected.emit(info)


class _AiInstallWorker(QThread):
    """Runs the 1-click AI pack provisioning with progress + cooperative cancel."""

    progress = Signal(str, float, str)
    installed = Signal()
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:  # pragma: no cover - long running install
        try:
            ai_runtime.install_ai_pack(
                progress_cb=lambda stage, pct, detail: self.progress.emit(
                    str(stage), float(pct), str(detail)
                ),
                cancel_event=self._cancel,
            )
        except ai_runtime.AiPackCancelled:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001 - report every failure to the UI
            _log.warning("AI pack installation failed: %s", exc)
            self.failed.emit(str(exc))
        else:
            self.installed.emit()


class _AiUninstallWorker(QThread):
    """Removes the AI runtime + base models without touching imported voices."""

    done = Signal(bool, str)

    def run(self) -> None:  # pragma: no cover - filesystem heavy
        try:
            ai_runtime.uninstall_ai_pack(remove_voices=False)
        except Exception as exc:  # noqa: BLE001
            _log.warning("AI pack uninstall failed: %s", exc)
            self.done.emit(False, str(exc))
        else:
            self.done.emit(True, "")


class _VoiceImportWorker(QThread):
    """Imports an RVC model or prepares an instant-clone reference off the GUI thread."""

    done = Signal(str, object, str)  # kind, entry dict, error

    def __init__(
        self,
        kind: str,
        src_path: Path,
        display_name: str = "",
        parent=None,
        *,
        cleanup_src: bool = False,
    ) -> None:
        super().__init__(parent)
        self._kind = "clone" if str(kind) == "clone" else "rvc"
        self._src = Path(src_path)
        self._name = str(display_name or "")
        self._cleanup_src = bool(cleanup_src)

    def run(self) -> None:  # pragma: no cover - ffmpeg / archive extraction
        try:
            if self._kind == "clone":
                entry = ai_runtime.import_clone_reference(self._src, display_name=self._name or None)
            else:
                entry = ai_runtime.import_rvc_voice(self._src, display_name=self._name or None)
        except Exception as exc:  # noqa: BLE001
            _log.warning("Voice import failed: %s", exc)
            self.done.emit(self._kind, None, str(exc))
            return
        finally:
            if self._cleanup_src:
                try:
                    self._src.unlink(missing_ok=True)
                except OSError:
                    pass
        self.done.emit(self._kind, entry, "")


class _CommunityVoiceDownloadWorker(QThread):
    """Downloads and imports a verified community RVC v2 voice off the GUI thread."""

    progress = Signal(int, str)  # pct (0..100), voice label
    done = Signal(str, object, str)  # catalog_id, entry dict, error
    cancelled = Signal(str)  # catalog_id

    def __init__(self, catalog_id: str, display_name: str = "", parent=None) -> None:
        super().__init__(parent)
        self._catalog_id = str(catalog_id or "")
        self._display_name = str(display_name or "")
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:  # pragma: no cover - network I/O
        try:
            entry = ai_runtime.download_community_rvc_voice(
                self._catalog_id,
                display_name=self._display_name or None,
                progress_cb=lambda pct, label: self.progress.emit(
                    max(0, min(100, int(round(float(pct))))), str(label or "")
                ),
                cancel_event=self._cancel,
            )
        except ai_runtime.AiPackCancelled:
            self.cancelled.emit(self._catalog_id)
            return
        except Exception as exc:  # noqa: BLE001
            _log.warning("Community voice download failed (%s): %s", self._catalog_id, exc)
            self.done.emit(self._catalog_id, None, str(exc))
            return
        self.done.emit(self._catalog_id, entry, "")


class _ClipDecodeWorker(QThread):
    """Decodes any audio/video file to a temp 48 kHz mono WAV (up to 60 s) for offline AI voice test."""

    done = Signal(str, str, str)  # decoded_wav_path, display_name, error

    def __init__(self, src_path: Path, out_wav: Path, display_name: str, parent=None) -> None:
        super().__init__(parent)
        self._src = Path(src_path)
        self._out = Path(out_wav)
        self._name = str(display_name or self._src.stem)

    def run(self) -> None:  # pragma: no cover - ffmpeg decode
        try:
            import subprocess
            import effects

            if not self._src.is_file():
                raise FileNotFoundError(f"File not found: {self._src}")
            exe = effects.find_ffmpeg()
            self._out.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                exe, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(self._src),
                "-vn", "-sn", "-dn", "-map", "0:a:0",
                "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "1",
                "-t", "60",
                str(self._out),
            ]
            no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            res = subprocess.run(cmd, capture_output=True, text=True, creationflags=no_win, timeout=60)
            if res.returncode != 0 or not self._out.is_file() or self._out.stat().st_size <= 44:
                err = (res.stderr or "").strip().splitlines()
                raise RuntimeError(err[-1] if err else f"FFmpeg exit {res.returncode}")
            self.done.emit(str(self._out), self._name, "")
        except Exception as exc:  # noqa: BLE001
            _log.warning("Test clip decode failed for %s: %s", self._src, exc)
            try:
                self._out.unlink(missing_ok=True)
            except OSError:
                pass
            self.done.emit("", self._name, str(exc))


class _LiveStartWorker(QThread):
    """Loads the selected engine and starts live streaming without freezing the UI."""

    done = Signal(bool, str)

    def __init__(
        self,
        client: AiVoiceClient,
        mode: str,
        voice_path: str,
        index_path: str,
        params: dict,
        monitor: bool,
        monitor_volume: float,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._client = client
        self._mode = str(mode)
        self._voice_path = str(voice_path)
        self._index_path = str(index_path or "")
        self._params = dict(params or {})
        self._monitor = bool(monitor)
        self._monitor_volume = float(monitor_volume)

    def run(self) -> None:
        try:
            ok = self._client.load_voice(
                self._mode, self._voice_path, self._index_path, params=self._params
            )
            if not ok:
                self.done.emit(False, "")
                return
            started = self._client.start_live(
                monitor=self._monitor, monitor_volume=self._monitor_volume
            )
            self.done.emit(bool(started), "")
        except Exception as exc:  # noqa: BLE001
            _log.warning("Live voice start failed: %s", exc)
            self.done.emit(False, str(exc))


class _VoiceDropZone(QFrame):
    """Dashed drag-and-drop target matching ClipMic's existing import drop zone."""

    files_dropped = Signal(list)

    def __init__(self, hint: str, exts: tuple[str, ...], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setProperty("dragOver", False)
        self.setMinimumHeight(52)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._exts = tuple(exts)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(2)
        self._hint = QLabel(hint)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet(f"color: {_MUTED}; font-size: 12px; background: transparent;")
        lay.addWidget(self._hint)

    def set_hint(self, text: str) -> None:
        self._hint.setText(text)

    def _matching(self, urls) -> list[str]:
        out: list[str] = []
        for url in urls:
            if not url.isLocalFile():
                continue
            local = Path(url.toLocalFile())
            if local.is_file() and local.suffix.lower() in self._exts:
                out.append(str(local))
        return out

    def _set_drag_over(self, active: bool) -> None:
        if bool(self.property("dragOver")) == active:
            return
        self.setProperty("dragOver", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and self._matching(event.mimeData().urls()):
            event.acceptProposedAction()
            self._set_drag_over(True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._set_drag_over(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self._set_drag_over(False)
        files = self._matching(event.mimeData().urls()) if event.mimeData().hasUrls() else []
        if not files:
            event.ignore()
            return
        event.acceptProposedAction()
        self.files_dropped.emit(files)


# --------------------------------------------------------------------------------------
# Main page
# --------------------------------------------------------------------------------------
class VoiceChangerWidget(QWidget):
    """Dedicated Live AI Voice Changer page (dark OLED theme, full RTL support)."""

    live_state_changed = Signal(bool, str)
    hotkey_changed = Signal(str)
    status_toast = Signal(str)

    # Thread -> GUI bridges for the AiVoiceClient callbacks.
    _telemetry_ready = Signal(dict)
    _state_ready = Signal(bool)
    _engine_ready = Signal(dict)
    _error_ready = Signal(str)
    _convert_done = Signal(bool, str, str)
    _test_preview_done = Signal(int)

    _PITCH_CHIPS: tuple[int, ...] = (-10, -4, 0, 6, 10)

    def __init__(
        self,
        injector,
        config: dict,
        clips_provider: Callable[[], list[ClipEntry]],
        on_config_changed: Optional[Callable[[], None]] = None,
        on_request_apo_update: Optional[Callable[[], None]] = None,
        on_clip_cloned: Optional[Callable[[Path, str], None]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        from ui import HotkeyCaptureButton  # lazy: ui.py imports this module

        self._injector = injector
        self._config = config if isinstance(config, dict) else {}
        self._clips_provider = clips_provider
        self._on_config_changed = on_config_changed
        self._on_request_apo_update = on_request_apo_update
        self._on_clip_cloned = on_clip_cloned
        self._hotkey_button_cls = HotkeyCaptureButton

        # ---- runtime state -------------------------------------------------
        self._client: Optional[AiVoiceClient] = None
        self._gpu: Optional[ai_runtime.GpuInfo] = None
        self._gpu_worker: Optional[_GpuDetectWorker] = None
        self._install_worker: Optional[_AiInstallWorker] = None
        self._uninstall_worker: Optional[_AiUninstallWorker] = None
        self._import_worker: Optional[_VoiceImportWorker] = None
        self._catalog_worker: Optional[_CommunityVoiceDownloadWorker] = None
        self._catalog_downloading_name = ""
        self._catalog_category = "all"
        self._live_worker: Optional[_LiveStartWorker] = None
        self._apo_status: dict = {}
        self._live_active = False
        self._live_starting = False
        self._shutting_down = False
        self._pack_installed = False
        self._status_key: Optional[str] = None
        self._status_kwargs: dict = {}
        self._last_telemetry: dict = {}
        self._rvc_voices: list[dict] = []
        self._clone_refs: list[dict] = []
        self._active_voice_label = ""
        self._converting_clip_name = ""
        self._clip_decode_worker: Optional[_ClipDecodeWorker] = None
        self._test_source_wav: Optional[Path] = None
        self._test_source_is_temp = False
        self._test_result_wav: Optional[Path] = None
        self._test_clip_name = ""
        self._test_voice_label = ""
        self._test_preview_kind = ""  # "", "ai", or "orig"
        self._test_preview_gen = 0

        self.setObjectName("VoiceChangerPage")
        self.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft if is_rtl() else Qt.LayoutDirection.LeftToRight
        )
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._persist_timer = QTimer(self)
        self._persist_timer.setSingleShot(True)
        self._persist_timer.setInterval(350)
        self._persist_timer.timeout.connect(self._flush_pending_changes)

        self._telemetry_ready.connect(self._on_telemetry_signal)
        self._state_ready.connect(self._on_state_signal)
        self._engine_ready.connect(self._on_engine_signal)
        self._error_ready.connect(self._on_error_signal)
        self._convert_done.connect(self._on_convert_done)
        self._test_preview_done.connect(self._on_test_preview_done)

        self._build_ui()
        self._pack_installed = self._detect_pack_installed()
        self._refresh_pack_visibility()
        self.retranslate_ui()
        self._reload_voice_lists()
        self._start_gpu_detection()

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self._scroll)

        host = QWidget()
        host.setObjectName("VoiceChangerHost")
        self._body = QVBoxLayout(host)
        self._body.setContentsMargins(0, 0, 4, 0)
        self._body.setSpacing(10)
        self._scroll.setWidget(host)

        self._body.addWidget(self._build_apo_banner())
        self._body.addWidget(self._build_setup_card())
        self._body.addWidget(self._build_master_card())
        self._body.addWidget(self._build_mode_card())
        self._body.addWidget(self._build_tuning_card())
        self._body.addStretch(1)

    # ---- 1. APO dry-tap banner ----------------------------------------
    def _build_apo_banner(self) -> QFrame:
        banner = QFrame()
        banner.setObjectName("AiApoBanner")
        banner.setStyleSheet(
            "QFrame#AiApoBanner { background-color: #2b2112; border: 1px solid #6b4c1a;"
            " border-radius: 7px; }"
        )
        lay = QHBoxLayout(banner)
        lay.setContentsMargins(12, 7, 10, 7)
        lay.setSpacing(10)
        dot = QFrame()
        dot.setFixedSize(8, 8)
        dot.setStyleSheet(f"background-color: {_AMBER}; border-radius: 4px; border: none;")
        self._apo_banner_lbl = QLabel()
        self._apo_banner_lbl.setWordWrap(True)
        self._apo_banner_lbl.setStyleSheet(
            "color: #fde68a; font-size: 12px; font-weight: 600; background: transparent;"
        )
        self._apo_banner_btn = QPushButton()
        self._apo_banner_btn.setObjectName("Primary")
        self._apo_banner_btn.setMinimumHeight(28)
        self._apo_banner_btn.clicked.connect(self._on_apo_banner_clicked)
        lay.addWidget(dot)
        lay.addWidget(self._apo_banner_lbl, 1)
        lay.addWidget(self._apo_banner_btn)
        banner.setVisible(False)
        self._apo_banner = banner
        return banner

    def _build_setup_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(7)

        self._setup_title = QLabel()
        self._setup_title.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {_TEXT};")
        self._setup_desc = QLabel()
        self._setup_desc.setWordWrap(True)
        self._setup_desc.setStyleSheet(f"color: {_MUTED}; font-size: 12px;")

        gpu_row = QHBoxLayout()
        gpu_row.setSpacing(8)
        self._gpu_lbl = _muted_label(mono=True)
        self._gpu_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._gpu_preset_lbl = _muted_label(mono=True)
        gpu_row.addWidget(self._gpu_lbl, 1)
        gpu_row.addWidget(self._gpu_preset_lbl)

        self._setup_size_lbl = _muted_label()
        self._nonnvidia_lbl = QLabel()
        self._nonnvidia_lbl.setWordWrap(True)
        self._nonnvidia_lbl.setStyleSheet(f"color: {_AMBER}; font-size: 12px; font-weight: 600;")
        self._nonnvidia_lbl.setVisible(False)

        self._install_bar = QProgressBar()
        self._install_bar.setRange(0, 100)
        self._install_bar.setValue(0)
        self._install_bar.setVisible(False)
        self._stage_lbl = _muted_label(mono=True)
        self._stage_lbl.setVisible(False)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._install_btn = QPushButton()
        self._install_btn.setObjectName("Primary")
        self._install_btn.setIcon(_icon("download", "#121212", 14))
        self._install_btn.setIconSize(QSize(14, 14))
        self._install_btn.setMinimumHeight(34)
        self._install_btn.clicked.connect(self._on_install_clicked)
        self._install_cancel_btn = QPushButton()
        self._install_cancel_btn.setMinimumHeight(34)
        self._install_cancel_btn.setVisible(False)
        self._install_cancel_btn.clicked.connect(self._on_install_cancel)
        btn_row.addWidget(self._install_btn, 1)
        btn_row.addWidget(self._install_cancel_btn)

        lay.addWidget(self._setup_title)
        lay.addWidget(self._setup_desc)
        lay.addLayout(gpu_row)
        lay.addWidget(self._setup_size_lbl)
        lay.addWidget(self._nonnvidia_lbl)
        lay.addWidget(self._install_bar)
        lay.addWidget(self._stage_lbl)
        lay.addLayout(btn_row)
        self._setup_card = card
        return card

    # ---- 3. master live control ---------------------------------------
    def _build_master_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        live_row = QHBoxLayout()
        live_row.setSpacing(8)
        self._live_btn = QPushButton()
        self._live_btn.setCheckable(True)
        self._live_btn.setMinimumHeight(52)
        self._live_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._live_btn.setStyleSheet(
            "QPushButton {"
            " background-color: #121a15; border: 1px solid #2a4735;"
            " border-top: 1px solid #365a44; border-bottom: 3px solid #0d1410;"
            " border-radius: 7px; color: #65d692; font-weight: 800;"
            " font-size: 14px; letter-spacing: 1px; padding: 10px 16px; }"
            "QPushButton:hover { background-color: #18241d; border-color: #3a634a; color: #7ee3a6; }"
            "QPushButton:checked { background-color: #1f3a2b; border: 1px solid #65d692;"
            " color: #d9ffe7; }"
            "QPushButton:disabled { background-color: #1a1c1f; color: #4d525c;"
            " border: 1px solid #191b1e; }"
        )
        self._live_btn.toggled.connect(self._on_live_button_toggled)

        hk_col = QVBoxLayout()
        hk_col.setSpacing(3)
        self._hk_lbl = _muted_label(size=11)
        self._hotkey_btn = self._hotkey_button_cls(str(self._config.get("ai_voice_hotkey", "F7") or ""))
        self._hotkey_btn.setMinimumHeight(30)
        self._hotkey_btn.setMinimumWidth(96)
        self._hotkey_btn.hotkey_changed.connect(self._on_hotkey_changed)
        hk_col.addWidget(self._hk_lbl)
        hk_col.addWidget(self._hotkey_btn)

        live_row.addWidget(self._live_btn, 1)
        live_row.addLayout(hk_col)
        lay.addLayout(live_row)

        self._hint_lbl = QLabel()
        self._hint_lbl.setWordWrap(True)
        self._hint_lbl.setStyleSheet(f"color: {_MUTED}; font-size: 12px;")
        lay.addWidget(self._hint_lbl)

        mon_row = QHBoxLayout()
        mon_row.setSpacing(8)
        self._monitor_chk = QCheckBox()
        self._monitor_chk.setChecked(bool(self._config.get("ai_voice_monitor", False)))
        self._monitor_chk.toggled.connect(self._on_monitor_toggled)
        self._monitor_slider = QSlider(Qt.Orientation.Horizontal)
        self._monitor_slider.setRange(0, 150)
        self._monitor_slider.setValue(
            int(round(float(self._config.get("ai_voice_monitor_volume", 0.85) or 0.85) * 100))
        )
        self._monitor_slider.setMinimumWidth(90)
        self._monitor_slider.setEnabled(self._monitor_chk.isChecked())
        self._monitor_slider.valueChanged.connect(self._on_monitor_volume_changed)
        self._monitor_val = _muted_label(mono=True)
        mon_row.addWidget(self._monitor_chk)
        mon_row.addWidget(self._monitor_slider, 1)
        mon_row.addWidget(self._monitor_val)
        lay.addLayout(mon_row)

        self._telemetry = QFrame()
        self._telemetry.setObjectName("OledReadout")
        tel_lay = QHBoxLayout(self._telemetry)
        tel_lay.setContentsMargins(10, 6, 10, 6)
        tel_lay.setSpacing(8)
        self._telemetry_dot = QFrame()
        self._telemetry_dot.setFixedSize(6, 6)
        self._telemetry_dot.setStyleSheet(
            f"background-color: #4d525c; border-radius: 2px; border: none;"
        )
        self._telemetry_lbl = QLabel()
        self._telemetry_lbl.setStyleSheet(
            f"color: {_GREEN}; font-family: {_MONO_FONT}; font-size: 11px; font-weight: 500;"
        )
        tel_lay.addWidget(self._telemetry_dot)
        tel_lay.addWidget(self._telemetry_lbl, 1)
        lay.addWidget(self._telemetry)

        self._status_lbl = _muted_label(mono=True)
        self._status_lbl.setWordWrap(True)
        lay.addWidget(self._status_lbl)

        self._master_card = card
        return card

    # ---- 4. dual-mode switcher ----------------------------------------
    def _build_mode_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        seg = QFrame()
        seg.setObjectName("SegmentedControl")
        seg_lay = QHBoxLayout(seg)
        seg_lay.setContentsMargins(3, 3, 3, 3)
        seg_lay.setSpacing(2)
        self._mode_pro_btn = QPushButton()
        self._mode_pro_btn.setObjectName("BufPresetBtn")
        self._mode_pro_btn.setCheckable(True)
        self._mode_pro_btn.setChecked(True)
        self._mode_pro_btn.setMinimumHeight(28)
        self._mode_pro_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mode_pro_btn.clicked.connect(lambda: self._set_mode_page(0))
        self._mode_clone_btn = QPushButton()
        self._mode_clone_btn.setObjectName("BufPresetBtn")
        self._mode_clone_btn.setCheckable(True)
        self._mode_clone_btn.setMinimumHeight(28)
        self._mode_clone_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mode_clone_btn.clicked.connect(lambda: self._set_mode_page(1))
        seg_lay.addWidget(self._mode_pro_btn, 1)
        seg_lay.addWidget(self._mode_clone_btn, 1)

        self._tips_btn = QPushButton()
        self._tips_btn.setObjectName("ExportCard")
        self._tips_btn.setCheckable(True)
        self._tips_btn.setMinimumHeight(32)
        self._tips_btn.setMaximumWidth(96)
        self._tips_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._tips_btn.toggled.connect(self._on_tips_toggled)

        top_row.addWidget(seg, 1)
        top_row.addWidget(self._tips_btn)
        lay.addLayout(top_row)

        self._tips_panel = QFrame()
        self._tips_panel.setObjectName("TipsPanel")
        self._tips_panel.setStyleSheet(
            "QFrame#TipsPanel { background-color: #16181c; border: 1px solid #262930;"
            " border-radius: 6px; }"
        )
        tips_lay = QVBoxLayout(self._tips_panel)
        tips_lay.setContentsMargins(10, 8, 10, 8)
        tips_lay.setSpacing(0)
        self._tips_lbl = QLabel()
        self._tips_lbl.setTextFormat(Qt.TextFormat.RichText)
        self._tips_lbl.setWordWrap(True)
        self._tips_lbl.setStyleSheet(
            f"color: #cbd5e1; font-size: 11px; line-height: 1.45; background: transparent;"
        )
        tips_lay.addWidget(self._tips_lbl)
        self._tips_panel.setVisible(False)
        lay.addWidget(self._tips_panel)

        self._mode_stack = QStackedWidget()
        self._mode_stack.addWidget(self._build_pro_page())
        self._mode_stack.addWidget(self._build_clone_page())
        lay.addWidget(self._mode_stack)

        self._mode_card = card
        return card

    def _build_pro_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(7)

        self._rvc_drop = _VoiceDropZone("", _RVC_EXTS)
        self._rvc_drop.files_dropped.connect(lambda files: self._import_voice_files(files, "rvc"))
        lay.addWidget(self._rvc_drop)

        pro_btns = QHBoxLayout()
        pro_btns.setContentsMargins(0, 0, 0, 0)
        pro_btns.setSpacing(6)
        self._rvc_import_btn = QPushButton()
        self._rvc_import_btn.setIcon(_icon("upload", _TEXT, 13))
        self._rvc_import_btn.setIconSize(QSize(13, 13))
        self._rvc_import_btn.clicked.connect(lambda: self._browse_import("rvc"))

        self._catalog_toggle_btn = QPushButton()
        self._catalog_toggle_btn.setObjectName("Accent")
        self._catalog_toggle_btn.setCheckable(True)
        self._catalog_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._catalog_toggle_btn.toggled.connect(self._on_catalog_toggled)

        pro_btns.addWidget(self._rvc_import_btn, 1)
        pro_btns.addWidget(self._catalog_toggle_btn, 1)
        lay.addLayout(pro_btns)

        self._catalog_panel = QFrame()
        self._catalog_panel.setObjectName("CatalogPanel")
        self._catalog_panel.setStyleSheet(
            "QFrame#CatalogPanel { background-color: #16181c; border: 1px solid #262930;"
            " border-radius: 6px; }"
        )
        cat_lay = QVBoxLayout(self._catalog_panel)
        cat_lay.setContentsMargins(8, 8, 8, 8)
        cat_lay.setSpacing(6)

        cat_pills = QHBoxLayout()
        cat_pills.setContentsMargins(0, 0, 0, 0)
        cat_pills.setSpacing(4)
        self._catalog_cat_btns: dict[str, QPushButton] = {}
        for cat_key in ("all", "arab_stars", "arab_creators", "characters"):
            btn = QPushButton()
            btn.setObjectName("BufPresetBtn")
            btn.setCheckable(True)
            btn.setChecked(cat_key == "all")
            btn.setMinimumHeight(24)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, ck=cat_key: self._set_catalog_category(ck))
            self._catalog_cat_btns[cat_key] = btn
            cat_pills.addWidget(btn)
        cat_pills.addStretch(1)
        cat_lay.addLayout(cat_pills)

        self._catalog_search = QLineEdit()
        self._catalog_search.setClearButtonEnabled(True)
        self._catalog_search.setMinimumHeight(26)
        self._catalog_search.textChanged.connect(lambda _txt: self._rebuild_catalog_rows())
        cat_lay.addWidget(self._catalog_search)

        self._catalog_prog_wrap = QWidget()
        prog_lay = QHBoxLayout(self._catalog_prog_wrap)
        prog_lay.setContentsMargins(0, 0, 0, 0)
        prog_lay.setSpacing(6)
        self._catalog_prog_lbl = _muted_label(size=11)
        self._catalog_prog = QProgressBar()
        self._catalog_prog.setRange(0, 100)
        self._catalog_prog.setValue(0)
        self._catalog_prog.setTextVisible(True)
        self._catalog_prog.setFixedHeight(16)
        self._catalog_cancel_btn = QPushButton()
        self._catalog_cancel_btn.setObjectName("Danger")
        self._catalog_cancel_btn.setMinimumHeight(24)
        self._catalog_cancel_btn.clicked.connect(self._on_catalog_cancel)
        prog_lay.addWidget(self._catalog_prog_lbl)
        prog_lay.addWidget(self._catalog_prog, 1)
        prog_lay.addWidget(self._catalog_cancel_btn)
        self._catalog_prog_wrap.setVisible(False)
        cat_lay.addWidget(self._catalog_prog_wrap)

        self._catalog_scroll = QScrollArea()
        self._catalog_scroll.setWidgetResizable(True)
        self._catalog_scroll.setMinimumHeight(140)
        self._catalog_scroll.setMaximumHeight(230)
        self._catalog_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        cat_host = QWidget()
        self._catalog_list_lay = QVBoxLayout(cat_host)
        self._catalog_list_lay.setContentsMargins(0, 0, 4, 0)
        self._catalog_list_lay.setSpacing(5)
        self._catalog_list_lay.addStretch(1)
        self._catalog_scroll.setWidget(cat_host)
        cat_lay.addWidget(self._catalog_scroll)

        self._catalog_empty = QLabel()
        self._catalog_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._catalog_empty.setStyleSheet(f"color: {_MUTED}; font-size: 11px; background: transparent;")
        self._catalog_empty.setVisible(False)
        cat_lay.addWidget(self._catalog_empty)

        self._catalog_panel.setVisible(False)
        lay.addWidget(self._catalog_panel)

        self._rvc_scroll = QScrollArea()
        self._rvc_scroll.setWidgetResizable(True)
        self._rvc_scroll.setMinimumHeight(150)
        self._rvc_scroll.setMaximumHeight(240)
        self._rvc_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rvc_host = QWidget()
        self._rvc_list_lay = QVBoxLayout(rvc_host)
        self._rvc_list_lay.setContentsMargins(0, 0, 4, 0)
        self._rvc_list_lay.setSpacing(6)
        self._rvc_list_lay.addStretch(1)
        self._rvc_scroll.setWidget(rvc_host)
        lay.addWidget(self._rvc_scroll)

        self._rvc_empty = QLabel()
        self._rvc_empty.setWordWrap(True)
        self._rvc_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._rvc_empty.setStyleSheet(f"color: {_MUTED}; font-size: 12px;")
        lay.addWidget(self._rvc_empty)
        return page

    def _build_clone_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(7)

        self._clone_drop = _VoiceDropZone("", _AUDIO_EXTS)
        self._clone_drop.files_dropped.connect(lambda files: self._import_voice_files(files, "clone"))
        lay.addWidget(self._clone_drop)

        self._clone_upload_btn = QPushButton()
        self._clone_upload_btn.setIcon(_icon("upload", _TEXT, 13))
        self._clone_upload_btn.setIconSize(QSize(13, 13))
        self._clone_upload_btn.clicked.connect(lambda: self._browse_import("clone"))
        lay.addWidget(self._clone_upload_btn)

        from_clips = QHBoxLayout()
        from_clips.setSpacing(6)
        self._clone_from_lbl = _muted_label(size=12)
        self._clone_source_combo = QComboBox()
        self._clone_source_combo.setMinimumWidth(150)
        self._clone_source_btn = QPushButton()
        self._clone_source_btn.setObjectName("Accent")
        self._clone_source_btn.clicked.connect(self._clone_from_library_clip)
        from_clips.addWidget(self._clone_from_lbl)
        from_clips.addWidget(self._clone_source_combo, 1)
        from_clips.addWidget(self._clone_source_btn)
        lay.addLayout(from_clips)

        self._clone_scroll = QScrollArea()
        self._clone_scroll.setWidgetResizable(True)
        self._clone_scroll.setMinimumHeight(130)
        self._clone_scroll.setMaximumHeight(220)
        self._clone_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        clone_host = QWidget()
        self._clone_list_lay = QVBoxLayout(clone_host)
        self._clone_list_lay.setContentsMargins(0, 0, 4, 0)
        self._clone_list_lay.setSpacing(6)
        self._clone_list_lay.addStretch(1)
        self._clone_scroll.setWidget(clone_host)
        lay.addWidget(self._clone_scroll)

        self._clone_empty = QLabel()
        self._clone_empty.setWordWrap(True)
        self._clone_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._clone_empty.setStyleSheet(f"color: {_MUTED}; font-size: 12px;")
        lay.addWidget(self._clone_empty)
        return page

    # ---- 5. tuning + bonus offline clip clone --------------------------
    def _build_tuning_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        self._tuning_title = QLabel()
        self._tuning_title.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {_TEXT};")
        lay.addWidget(self._tuning_title)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)

        self._pitch_lbl = _muted_label(size=12)
        self._pitch_val = _muted_label(mono=True)
        self._pitch_slider = QSlider(Qt.Orientation.Horizontal)
        self._pitch_slider.setRange(-12, 12)
        self._pitch_slider.setValue(int(self._config.get("ai_voice_pitch", 0) or 0))
        self._pitch_slider.setTickPosition(QSlider.TickPosition.NoTicks)
        self._pitch_slider.valueChanged.connect(self._on_pitch_changed)
        self._pitch_slider.sliderReleased.connect(self._flush_pending_changes)

        grid.addWidget(self._pitch_lbl, 0, 0)
        grid.addWidget(self._pitch_val, 0, 1, Qt.AlignmentFlag.AlignRight)
        grid.addWidget(self._pitch_slider, 1, 0, 1, 2)

        chips = QHBoxLayout()
        chips.setSpacing(4)
        self._pitch_chips: dict[int, QPushButton] = {}
        for value in self._PITCH_CHIPS:
            chip = QPushButton(ltr(f"{value:+d}"))
            chip.setObjectName("BufPresetBtn")
            chip.setCheckable(True)
            chip.setMinimumHeight(24)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _=False, v=value: self._pitch_slider.setValue(v))
            self._pitch_chips[value] = chip
            chips.addWidget(chip)
        chips.addStretch(1)
        grid.addLayout(chips, 2, 0, 1, 2)

        self._vad_lbl = _muted_label(size=12)
        self._vad_val = _muted_label(mono=True)
        self._vad_slider = QSlider(Qt.Orientation.Horizontal)
        self._vad_slider.setRange(10, 90)
        self._vad_slider.setValue(
            int(round(float(self._config.get("ai_voice_vad_threshold", 0.45) or 0.45) * 100))
        )
        self._vad_slider.valueChanged.connect(self._on_vad_changed)
        self._vad_slider.sliderReleased.connect(self._flush_pending_changes)
        grid.addWidget(self._vad_lbl, 3, 0)
        grid.addWidget(self._vad_val, 3, 1, Qt.AlignmentFlag.AlignRight)
        grid.addWidget(self._vad_slider, 4, 0, 1, 2)

        self._perf_lbl = _muted_label(size=12)
        self._perf_combo = QComboBox()
        self._perf_combo.setMinimumHeight(28)
        for key in ("auto", "low_vram", "balanced", "high"):
            self._perf_combo.addItem(_preset_label(key), key)
        current = str(self._config.get("ai_voice_preset", "auto") or "auto")
        idx = self._perf_combo.findData(current)
        self._perf_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._perf_combo.currentIndexChanged.connect(self._on_preset_changed)
        grid.addWidget(self._perf_lbl, 5, 0)
        grid.addWidget(self._perf_combo, 5, 1)
        grid.setColumnStretch(0, 1)
        lay.addLayout(grid)

        divider = QFrame()
        divider.setObjectName("Divider")
        lay.addWidget(divider)

        self._clipclone_title = QLabel()
        self._clipclone_title.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {_TEXT};")
        self._clipclone_desc = QLabel()
        self._clipclone_desc.setWordWrap(True)
        self._clipclone_desc.setStyleSheet(f"color: {_MUTED}; font-size: 12px;")
        clip_row = QHBoxLayout()
        clip_row.setSpacing(6)
        self._clip_combo = QComboBox()
        self._clip_combo.setMinimumWidth(160)
        self._clipclone_btn = QPushButton()
        self._clipclone_btn.setObjectName("Accent")
        self._clipclone_btn.clicked.connect(self._clone_selected_clip)
        clip_row.addWidget(self._clip_combo, 1)
        clip_row.addWidget(self._clipclone_btn)

        file_row = QHBoxLayout()
        file_row.setSpacing(6)
        self._clipfile_drop = _VoiceDropZone("", _AUDIO_EXTS)
        self._clipfile_drop.setMinimumHeight(40)
        self._clipfile_drop.setMaximumHeight(46)
        self._clipfile_drop.files_dropped.connect(self._on_test_files_dropped)
        self._clipfile_btn = QPushButton()
        self._clipfile_btn.setIcon(_icon("upload", _TEXT, 13))
        self._clipfile_btn.setIconSize(QSize(13, 13))
        self._clipfile_btn.clicked.connect(self._browse_test_clip_file)
        file_row.addWidget(self._clipfile_drop, 1)
        file_row.addWidget(self._clipfile_btn)

        self._test_result_bar = QFrame()
        self._test_result_bar.setObjectName("TestResultBar")
        self._test_result_bar.setStyleSheet(
            "QFrame#TestResultBar { background-color: #121a15; border: 1px solid #2a4735;"
            " border-radius: 6px; }"
        )
        self._test_result_bar.setVisible(False)
        res_lay = QVBoxLayout(self._test_result_bar)
        res_lay.setContentsMargins(10, 8, 10, 8)
        res_lay.setSpacing(6)
        self._test_result_lbl = QLabel()
        self._test_result_lbl.setWordWrap(True)
        self._test_result_lbl.setStyleSheet(
            f"color: {_GREEN}; font-size: 12px; font-weight: 600; background: transparent;"
        )
        res_btns = QHBoxLayout()
        res_btns.setSpacing(6)
        self._test_play_ai_btn = QPushButton()
        self._test_play_ai_btn.setObjectName("Accent")
        self._test_play_ai_btn.setIcon(_icon("play", _GREEN, 12))
        self._test_play_ai_btn.setIconSize(QSize(12, 12))
        self._test_play_ai_btn.clicked.connect(lambda: self._toggle_test_preview("ai"))
        self._test_play_orig_btn = QPushButton()
        self._test_play_orig_btn.setIcon(_icon("play", _TEXT, 12))
        self._test_play_orig_btn.setIconSize(QSize(12, 12))
        self._test_play_orig_btn.clicked.connect(lambda: self._toggle_test_preview("orig"))
        self._test_reconvert_btn = QPushButton()
        self._test_reconvert_btn.setIcon(_icon("refresh", _TEXT, 12))
        self._test_reconvert_btn.setIconSize(QSize(12, 12))
        self._test_reconvert_btn.clicked.connect(self._reconvert_last_clip)
        self._test_save_btn = QPushButton()
        self._test_save_btn.setObjectName("Primary")
        self._test_save_btn.clicked.connect(self._save_test_result_to_soundboard)
        res_btns.addWidget(self._test_play_ai_btn)
        res_btns.addWidget(self._test_play_orig_btn)
        res_btns.addWidget(self._test_reconvert_btn)
        res_btns.addStretch(1)
        res_btns.addWidget(self._test_save_btn)
        res_lay.addWidget(self._test_result_lbl)
        res_lay.addLayout(res_btns)

        lay.addWidget(self._clipclone_title)
        lay.addWidget(self._clipclone_desc)
        lay.addLayout(clip_row)
        lay.addLayout(file_row)
        lay.addWidget(self._test_result_bar)

        self._advanced_btn = QPushButton()
        self._advanced_btn.setObjectName("SectionToggle")
        self._advanced_btn.setCheckable(True)
        self._advanced_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._advanced_btn.setIcon(_icon("chevron_right", _MUTED, 13))
        self._advanced_btn.setIconSize(QSize(13, 13))
        self._advanced_btn.toggled.connect(self._on_advanced_toggled)
        adv_row = QHBoxLayout()
        adv_row.addWidget(self._advanced_btn)
        adv_row.addStretch(1)
        lay.addLayout(adv_row)

        self._advanced = QWidget()
        adv_lay = QGridLayout(self._advanced)
        adv_lay.setContentsMargins(0, 2, 0, 0)
        adv_lay.setHorizontalSpacing(10)
        adv_lay.setVerticalSpacing(6)
        self._f0_lbl = _muted_label(size=12)
        self._f0_combo = QComboBox()
        self._f0_combo.setMinimumHeight(28)
        self._f0_combo.addItem(t("ai.f0_fcpe"), "fcpe")
        self._f0_combo.addItem(t("ai.f0_rmvpe"), "rmvpe")
        f0_idx = self._f0_combo.findData(str(self._config.get("ai_voice_f0_method", "fcpe") or "fcpe"))
        self._f0_combo.setCurrentIndex(f0_idx if f0_idx >= 0 else 0)
        self._f0_combo.currentIndexChanged.connect(self._on_f0_changed)
        adv_lay.addWidget(self._f0_lbl, 0, 0)
        adv_lay.addWidget(self._f0_combo, 0, 1)

        self._index_lbl = _muted_label(size=12)
        self._index_val = _muted_label(mono=True)
        self._index_slider = QSlider(Qt.Orientation.Horizontal)
        self._index_slider.setRange(0, 100)
        self._index_slider.setValue(
            int(round(float(self._config.get("ai_voice_index_rate", 0.5) or 0.5) * 100))
        )
        self._index_slider.valueChanged.connect(self._on_index_changed)
        self._index_slider.sliderReleased.connect(self._flush_pending_changes)
        adv_lay.addWidget(self._index_lbl, 1, 0)
        adv_lay.addWidget(self._index_val, 1, 1, Qt.AlignmentFlag.AlignRight)
        adv_lay.addWidget(self._index_slider, 2, 0, 1, 2)

        self._diff_lbl = _muted_label(size=12)
        self._diff_spin = QSpinBox()
        self._diff_spin.setRange(4, 12)
        self._diff_spin.setValue(int(self._config.get("ai_voice_diffusion_steps", 6) or 6))
        self._diff_spin.setMinimumHeight(28)
        self._diff_spin.setKeyboardTracking(False)
        self._diff_spin.valueChanged.connect(self._on_diffusion_changed)
        adv_lay.addWidget(self._diff_lbl, 3, 0)
        adv_lay.addWidget(self._diff_spin, 3, 1)

        self._uninstall_btn = QPushButton()
        self._uninstall_btn.setObjectName("Danger")
        self._uninstall_btn.clicked.connect(self._on_uninstall_clicked)
        adv_lay.addWidget(self._uninstall_btn, 4, 0, 1, 2)
        adv_lay.setColumnStretch(0, 1)
        self._advanced.setVisible(False)
        lay.addWidget(self._advanced)

        self._tuning_card = card
        return card

    # ------------------------------------------------------------------
    # config helpers
    # ------------------------------------------------------------------
    def _cfg(self, key: str, default=None):
        return self._config.get(key, default)

    def _persist(self) -> None:
        if callable(self._on_config_changed):
            try:
                self._on_config_changed()
            except Exception:
                _log.debug("Persisting AI voice config failed.", exc_info=True)

    def _schedule_persist(self) -> None:
        self._persist_timer.start()

    def _flush_pending_changes(self) -> None:
        self._persist_timer.stop()
        self._persist()
        self._push_live_params()

    def _params(self) -> dict:
        preset = str(self._cfg("ai_voice_preset", "auto") or "auto")
        params = ai_runtime.preset_params(preset, self._gpu)
        params["pitch"] = int(self._cfg("ai_voice_pitch", 0) or 0)
        params["vad_threshold"] = round(float(self._cfg("ai_voice_vad_threshold", 0.45) or 0.45), 2)
        params["index_rate"] = round(float(self._cfg("ai_voice_index_rate", 0.5) or 0.5), 2)
        params["f0_method"] = str(self._cfg("ai_voice_f0_method", "fcpe") or "fcpe")
        params["diffusion_steps"] = int(self._cfg("ai_voice_diffusion_steps", 6) or 6)
        return params

    def _push_live_params(self) -> None:
        client = self._client
        if client is None or not client.live_active:
            return
        try:
            client.update_params(self._params())
        except Exception:
            _log.debug("Pushing live AI voice params failed.", exc_info=True)

    # ------------------------------------------------------------------
    # client + telemetry
    # ------------------------------------------------------------------
    def _ensure_client(self) -> AiVoiceClient:
        if self._client is None:
            self._client = AiVoiceClient(
                self._injector,
                on_telemetry=lambda data: self._telemetry_ready.emit(dict(data)),
                on_state_changed=lambda active: self._state_ready.emit(bool(active)),
                on_engine_loaded=lambda data: self._engine_ready.emit(dict(data)),
                on_error=lambda message: self._error_ready.emit(str(message)),
            )
        return self._client

    def _on_telemetry_signal(self, data: dict) -> None:
        if self._shutting_down:
            return
        self._last_telemetry = dict(data or {})
        self._render_telemetry()

    def _render_telemetry(self) -> None:
        data = self._last_telemetry or {}
        gpu_total_gb = float(self._gpu.vram_total_mb) / 1024.0 if self._gpu is not None else 0.0
        total_gb = float(data.get("vram_total_mb") or 0) / 1024.0 or gpu_total_gb
        used_gb = float(data.get("vram_used_mb") or 0) / 1024.0
        speaking = bool(data.get("vad_speaking"))
        latency = data.get("latency_ms")
        latency_txt = ltr(f"{float(latency):.0f} ms") if latency is not None else ltr("-- ms")
        preset = _preset_label(str(self._cfg("ai_voice_preset", "auto") or "auto"))
        self._telemetry_lbl.setText(
            t(
                "ai.telemetry",
                latency=latency_txt,
                used=ltr(f"{used_gb:.1f}"),
                total=ltr(f"{total_gb:.1f}") if total_gb > 0 else ltr("--"),
                vad=t("ai.vad_speaking") if speaking else t("ai.vad_idle"),
                preset=preset,
            )
        )
        dot = _GREEN if speaking else (_GREEN_DIM if self._live_active else "#4d525c")
        self._telemetry_dot.setStyleSheet(
            f"background-color: {dot}; border-radius: 2px; border: none;"
        )

    def _on_state_signal(self, active: bool) -> None:
        if self._shutting_down:
            return
        self._live_active = bool(active)
        self._set_live_checked(bool(active))
        self._update_live_state_ui()

    def _on_engine_signal(self, data: dict) -> None:
        if self._shutting_down:
            return
        voice = str(data.get("voice") or "")
        if voice and not self._active_voice_label:
            self._active_voice_label = Path(voice).stem
        self._update_live_state_ui()

    def _on_error_signal(self, message: str) -> None:
        if self._shutting_down:
            return
        text = str(message or "").strip()
        if not text:
            return
        self._set_status_raw(text)
        self.status_toast.emit(text)

    # ------------------------------------------------------------------
    # live voice control
    # ------------------------------------------------------------------
    def toggle_live_voice(self) -> None:
        """Public entry point (header pill / global hotkey)."""
        if self._live_starting:
            return
        if self._live_active or (self._client is not None and self._client.live_active):
            self._stop_live()
            return
        self._set_live_checked(True)
        self._start_live()

    def _set_live_checked(self, checked: bool) -> None:
        self._live_btn.blockSignals(True)
        self._live_btn.setChecked(bool(checked))
        self._live_btn.blockSignals(False)

    def _on_live_button_toggled(self, checked: bool) -> None:
        if checked:
            self._start_live()
        else:
            self._stop_live()

    def _selected_voice(self) -> Optional[tuple[str, str, str, str]]:
        mode = str(self._cfg("ai_voice_mode", "rvc") or "rvc")
        if mode == "clone":
            ref_id = str(self._cfg("ai_voice_selected_clone", "") or "")
            entry = next((e for e in self._clone_refs if e.get("id") == ref_id), None)
            if entry is not None and Path(str(entry.get("wav_path") or "")).is_file():
                return "clone", str(entry["wav_path"]), "", str(entry.get("name") or "")
            return None
        voice_id = str(self._cfg("ai_voice_selected_rvc", "") or "")
        entry = next((e for e in self._rvc_voices if e.get("id") == voice_id), None)
        if entry is not None and Path(str(entry.get("pth_path") or "")).is_file():
            return (
                "rvc",
                str(entry["pth_path"]),
                str(entry.get("index_path") or ""),
                str(entry.get("name") or ""),
            )
        return None

    def _start_live(self) -> None:
        if self._live_starting or self._live_active:
            return
        if not self._pack_installed:
            self._pack_installed = self._detect_pack_installed()
        if not self._pack_installed:
            self._set_live_checked(False)
            QMessageBox.information(
                self, t("ai.err_pack_missing_title"), t("ai.err_pack_missing_body")
            )
            return
        selected = self._selected_voice()
        if selected is None:
            self._set_live_checked(False)
            QMessageBox.information(self, t("ai.err_no_voice_title"), t("ai.err_no_voice_body"))
            return

        mode, voice_path, index_path, label = selected
        self._active_voice_label = label
        self._live_starting = True
        self._live_btn.setEnabled(False)
        self._set_status("ai.live_starting")
        client = self._ensure_client()
        worker = _LiveStartWorker(
            client,
            mode,
            voice_path,
            index_path,
            self._params(),
            self._monitor_chk.isChecked(),
            self._monitor_slider.value() / 100.0,
            self,
        )
        worker.done.connect(self._on_live_start_done)
        worker.finished.connect(worker.deleteLater)
        self._live_worker = worker
        worker.start()

    def _on_live_start_done(self, ok: bool, error: str) -> None:
        self._live_worker = None
        self._live_starting = False
        if self._shutting_down:
            return
        self._live_btn.setEnabled(bool(self._pack_installed))
        if ok:
            self._live_active = True
            self._set_live_checked(True)
            self._set_status("ai.live_running")
            self.status_toast.emit(
                t("ai.live_active_toast", voice=self._active_voice_label or t("ai.voice_none"))
            )
        else:
            self._live_active = False
            self._set_live_checked(False)
            self._set_status_raw(error)
            QMessageBox.warning(
                self, t("ai.err_live_title"), error or t("ai.err_live_body")
            )
        self._update_live_state_ui()

    def _stop_live(self) -> None:
        self._live_active = False
        self._set_live_checked(False)
        client = self._client
        if client is not None:
            try:
                client.stop_live()
            except Exception:
                _log.debug("Stopping live voice failed.", exc_info=True)
        self._update_live_state_ui()
        if not self._shutting_down:
            self.status_toast.emit(t("ai.live_stopped_toast"))

    def _update_live_state_ui(self) -> None:
        active = bool(self._live_active)
        self._live_btn.setText(t("ai.live_btn_on") if active else t("ai.live_btn_off"))
        self._status_lbl.setStyleSheet(
            f"color: {_GREEN if active else _MUTED}; font-family: {_MONO_FONT}; font-size: 11px;"
        )
        self._render_telemetry()
        if not active:
            self._telemetry_dot.setStyleSheet(
                "background-color: #4d525c; border-radius: 2px; border: none;"
            )
        self.live_state_changed.emit(active, self._active_voice_label)

    def _on_hotkey_changed(self, hotkey: str) -> None:
        self._config["ai_voice_hotkey"] = str(hotkey or "").strip()
        self._persist()
        self.hotkey_changed.emit(self._config["ai_voice_hotkey"])

    def _on_monitor_toggled(self, checked: bool) -> None:
        self._monitor_slider.setEnabled(bool(checked))
        self._config["ai_voice_monitor"] = bool(checked)
        self._schedule_persist()
        client = self._client
        if client is not None and client.live_active:
            client.set_monitor(bool(checked), self._monitor_slider.value() / 100.0)

    def _on_monitor_volume_changed(self, value: int) -> None:
        self._monitor_val.setText(ltr(f"{int(value)}%"))
        self._config["ai_voice_monitor_volume"] = round(int(value) / 100.0, 2)
        self._schedule_persist()
        client = self._client
        if client is not None and client.live_active:
            client.set_monitor(self._monitor_chk.isChecked(), int(value) / 100.0)

    # ------------------------------------------------------------------
    # AI pack install / uninstall
    # ------------------------------------------------------------------
    def _detect_pack_installed(self) -> bool:
        try:
            return bool(ai_runtime.is_ai_pack_installed())
        except Exception:
            _log.debug("AI pack status check failed.", exc_info=True)
            return False

    def _refresh_pack_visibility(self) -> None:
        self._pack_installed = self._detect_pack_installed()
        self._setup_card.setVisible(not self._pack_installed)
        installed = self._pack_installed
        self._live_btn.setEnabled(installed)
        self._live_btn.setToolTip("" if installed else t("ai.err_pack_missing_body"))
        self._hint_lbl.setVisible(not installed)
        self._hint_lbl.setText(t("ai.setup_needed_hint"))
        self._uninstall_btn.setVisible(installed)
        self._set_live_checked(False)
        self._live_active = False
        self._update_live_state_ui()
        self._render_gpu_info()

    def _start_gpu_detection(self) -> None:
        if self._gpu is not None or (self._gpu_worker is not None and self._gpu_worker.isRunning()):
            return
        self._gpu_lbl.setText(t("ai.gpu_detecting"))
        worker = _GpuDetectWorker(self)
        worker.detected.connect(self._on_gpu_detected)
        worker.finished.connect(worker.deleteLater)
        self._gpu_worker = worker
        worker.start()

    def _on_gpu_detected(self, info) -> None:
        self._gpu_worker = None
        if self._shutting_down:
            return
        self._gpu = info if isinstance(info, ai_runtime.GpuInfo) else None
        if (
            self._gpu is not None
            and str(self._cfg("ai_voice_preset", "auto") or "auto") == "auto"
            and not bool(self._config.get("ai_voice_f0_manual", False))
        ):
            resolved = ai_runtime.preset_params("auto", self._gpu)
            auto_f0 = str(resolved.get("f0_method") or "fcpe")
            if self._config.get("ai_voice_f0_method") != auto_f0:
                self._config["ai_voice_f0_method"] = auto_f0
                f0_idx = self._f0_combo.findData(auto_f0)
                if f0_idx >= 0:
                    self._f0_combo.blockSignals(True)
                    self._f0_combo.setCurrentIndex(f0_idx)
                    self._f0_combo.blockSignals(False)
        self._render_gpu_info()
        self._render_telemetry()

    def _render_gpu_info(self) -> None:
        gpu = self._gpu
        if gpu is None:
            self._gpu_lbl.setText(t("ai.gpu_detecting"))
            self._gpu_preset_lbl.setText("")
            self._nonnvidia_lbl.setVisible(False)
            return
        vram_gb = max(0.0, float(gpu.vram_total_mb)) / 1024.0
        self._gpu_lbl.setText(
            t("ai.gpu_line", name=str(gpu.name or t("ai.gpu_unknown")), vram=ltr(f"{vram_gb:.1f}"))
        )
        self._gpu_preset_lbl.setText(
            t("ai.gpu_preset", preset=_preset_label(str(gpu.recommended_preset or "auto")))
        )
        non_nvidia = not bool(gpu.cuda_supported)
        self._nonnvidia_lbl.setText(t("ai.gpu_non_nvidia"))
        self._nonnvidia_lbl.setVisible(non_nvidia)

    def _on_install_clicked(self) -> None:
        if self._install_worker is not None and self._install_worker.isRunning():
            return
        self._install_bar.setVisible(True)
        self._stage_lbl.setVisible(True)
        self._install_bar.setValue(0)
        self._install_btn.setEnabled(False)
        self._install_cancel_btn.setEnabled(True)
        self._install_cancel_btn.setVisible(True)
        self._set_stage("ai.stage_preparing", 0.0)
        worker = _AiInstallWorker(self)
        worker.progress.connect(self._on_install_progress)
        worker.installed.connect(self._on_install_finished)
        worker.failed.connect(self._on_install_failed)
        worker.cancelled.connect(self._on_install_cancelled)
        worker.finished.connect(worker.deleteLater)
        self._install_worker = worker
        worker.start()

    def _on_install_progress(self, stage: str, pct: float, _detail: str) -> None:
        if self._shutting_down:
            return
        self._install_bar.setValue(int(max(0.0, min(100.0, pct))))
        self._set_stage(_STAGE_KEYS.get(stage, "ai.stage_preparing"), pct)

    def _set_stage(self, key: str, pct: float) -> None:
        self._stage_lbl.setText(
            t("ai.install_stage", stage=t(key), pct=ltr(f"{float(pct):.0f}%"))
        )

    def _on_install_cancel(self) -> None:
        worker = self._install_worker
        if worker is not None and worker.isRunning():
            worker.cancel()
            self._install_cancel_btn.setEnabled(False)
            self._stage_lbl.setText(t("ai.install_cancelling"))

    def _reset_install_controls(self) -> None:
        self._install_worker = None
        self._install_bar.setVisible(False)
        self._stage_lbl.setVisible(False)
        self._install_btn.setEnabled(True)
        self._install_cancel_btn.setVisible(False)
        self._install_cancel_btn.setEnabled(True)

    def _on_install_finished(self) -> None:
        self._reset_install_controls()
        if self._shutting_down:
            return
        self._refresh_pack_visibility()
        self.status_toast.emit(t("ai.install_done"))

    def _on_install_failed(self, error: str) -> None:
        self._reset_install_controls()
        if self._shutting_down:
            return
        self._set_stage("ai.stage_preparing", 0.0)
        QMessageBox.warning(self, t("ai.err_install_title"), t("ai.install_failed", err=error))

    def _on_install_cancelled(self) -> None:
        self._reset_install_controls()
        if self._shutting_down:
            return
        self.status_toast.emit(t("ai.install_cancelled"))

    def _on_uninstall_clicked(self) -> None:
        if self._uninstall_worker is not None and self._uninstall_worker.isRunning():
            return
        answer = QMessageBox.question(
            self,
            t("ai.uninstall_confirm_title"),
            t("ai.uninstall_confirm_body", path=ltr(str(paths.ai_dir()))),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._stop_live()
        self._uninstall_btn.setEnabled(False)
        self._set_status("ai.uninstall_busy")
        worker = _AiUninstallWorker(self)
        worker.done.connect(self._on_uninstall_done)
        worker.finished.connect(worker.deleteLater)
        self._uninstall_worker = worker
        worker.start()

    def _on_uninstall_done(self, ok: bool, error: str) -> None:
        self._uninstall_worker = None
        self._uninstall_btn.setEnabled(True)
        if self._shutting_down:
            return
        if not ok:
            QMessageBox.warning(self, t("ai.err_uninstall_title"), t("ai.uninstall_failed", err=error))
            return
        self._refresh_pack_visibility()
        self._set_status("ai.uninstall_done")
        self.status_toast.emit(t("ai.uninstall_done"))

    # ------------------------------------------------------------------
    # APO banner
    # ------------------------------------------------------------------
    def refresh_apo_status(self, status: dict) -> None:
        """Keep the Direct-Mic APO dry-tap banner in sync with MainWindow's status."""
        self._apo_status = dict(status or {})
        ready = bool(self._apo_status.get("dry_tap_ready"))
        self._apo_banner.setVisible(not ready)

    def _on_apo_banner_clicked(self) -> None:
        if callable(self._on_request_apo_update):
            try:
                self._on_request_apo_update()
            except Exception:
                _log.debug("APO update request failed.", exc_info=True)

    # ------------------------------------------------------------------
    # voice library
    # ------------------------------------------------------------------
    def _reload_voice_lists(self) -> None:
        self._rvc_voices = self._safe_list(ai_runtime.list_rvc_voices)
        self._clone_refs = self._safe_list(ai_runtime.list_clone_refs)
        self._rebuild_rvc_rows()
        self._rebuild_clone_rows()
        self._rebuild_catalog_rows()
        self.refresh_clips()

    # ------------------------------------------------------------------
    # tips & 1-click community RVC catalog
    # ------------------------------------------------------------------
    def _on_tips_toggled(self, checked: bool) -> None:
        self._tips_panel.setVisible(bool(checked))

    def _on_catalog_toggled(self, checked: bool) -> None:
        self._catalog_panel.setVisible(bool(checked))
        if checked:
            self._rebuild_catalog_rows()

    def _set_catalog_category(self, cat_key: str) -> None:
        self._catalog_category = str(cat_key or "all")
        for key, btn in self._catalog_cat_btns.items():
            btn.blockSignals(True)
            btn.setChecked(key == self._catalog_category)
            btn.blockSignals(False)
        self._rebuild_catalog_rows()

    def _format_catalog_name(self, item: dict) -> str:
        en = str(item.get("name_en") or "")
        ar = str(item.get("name_ar") or "")
        if get_lang() == "ar":
            return f"{ar} · {en}" if (ar and en and ar != en) else (ar or en)
        if item.get("category") in ("arab_stars", "arab_creators") and ar and ar != en:
            return f"{en} · {ar}"
        return en or ar

    def _rebuild_catalog_rows(self) -> None:
        if not hasattr(self, "_catalog_list_lay"):
            return
        self._clear_list_layout(self._catalog_list_lay)
        items = self._safe_list(ai_runtime.list_community_rvc_voices)
        query = self._catalog_search.text().strip().casefold()
        cat = self._catalog_category
        busy = self._catalog_worker is not None and self._catalog_worker.isRunning()
        shown = 0
        for item in items:
            if cat != "all" and item.get("category") != cat:
                continue
            if query:
                hay = f"{item.get('name_en', '')} {item.get('name_ar', '')} {item.get('id', '')}".casefold()
                if query not in hay:
                    continue
            self._catalog_list_lay.insertWidget(
                self._catalog_list_lay.count() - 1,
                self._build_catalog_row(item, busy=busy),
            )
            shown += 1
        self._catalog_empty.setVisible(shown == 0)
        self._catalog_scroll.setVisible(shown > 0)

    def _build_catalog_row(self, item: dict, *, busy: bool) -> QWidget:
        row = QFrame()
        row.setObjectName("CatalogRow")
        installed = bool(item.get("installed"))
        if installed:
            row.setStyleSheet(
                "QFrame#CatalogRow { background-color: #131c17; border: 1px solid #264231;"
                " border-radius: 6px; }"
            )
        else:
            row.setStyleSheet(
                "QFrame#CatalogRow { background-color: #202226; border: 1px solid #191b1e;"
                " border-radius: 6px; }"
            )
        lay = QHBoxLayout(row)
        lay.setContentsMargins(9, 5, 7, 5)
        lay.setSpacing(6)

        info = QVBoxLayout()
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(1)
        display = self._format_catalog_name(item)
        name_lbl = QLabel(display)
        name_lbl.setAlignment(_align())
        name_lbl.setWordWrap(True)
        name_lbl.setStyleSheet(f"color: {_TEXT}; font-size: 12px; font-weight: 700; background: transparent;")
        meta_lbl = QLabel(ltr(t("ai.pro_meta", size=f"~{int(item.get('approx_mb') or 0)}")))
        meta_lbl.setAlignment(_align())
        meta_lbl.setStyleSheet(
            f"color: {_MUTED}; font-family: {_MONO_FONT}; font-size: 10px; background: transparent;"
        )
        info.addWidget(name_lbl)
        info.addWidget(meta_lbl)

        cid = str(item.get("id") or "")
        installed_id = str(item.get("installed_id") or "")
        action_btn = QPushButton(t("ai.catalog_apply") if installed else t("ai.catalog_dl_apply"))
        action_btn.setObjectName("ExportCard" if installed else "Accent")
        action_btn.setMinimumHeight(25)
        action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        if installed:
            action_btn.clicked.connect(
                lambda _=False, vid=installed_id: self._select_voice(vid, "rvc")
            )
        else:
            action_btn.setEnabled(not busy)
            preferred_name = (
                str(item.get("name_ar") or item.get("name_en") or cid)
                if get_lang() == "ar"
                else str(item.get("name_en") or cid)
            )
            action_btn.clicked.connect(
                lambda _=False, cat_id=cid, dname=preferred_name: self._start_catalog_download(
                    cat_id, dname
                )
            )

        lay.addLayout(info, 1)
        lay.addWidget(action_btn)
        return row

    def _start_catalog_download(self, catalog_id: str, display_name: str) -> None:
        if self._catalog_worker is not None and self._catalog_worker.isRunning():
            return
        self._catalog_downloading_name = display_name
        self._catalog_prog.setValue(0)
        self._catalog_prog_lbl.setText(t("ai.catalog_downloading", name=display_name))
        self._catalog_prog_wrap.setVisible(True)
        worker = _CommunityVoiceDownloadWorker(catalog_id, display_name=display_name, parent=self)
        worker.progress.connect(self._on_catalog_progress)
        worker.done.connect(self._on_catalog_done)
        worker.cancelled.connect(self._on_catalog_cancelled)
        self._catalog_worker = worker
        self._rebuild_catalog_rows()
        worker.start()

    def _on_catalog_progress(self, pct: int, label: str) -> None:
        self._catalog_prog.setValue(max(0, min(100, int(pct))))
        if label:
            self._catalog_prog_lbl.setText(t("ai.catalog_downloading", name=label))

    def _on_catalog_cancel(self) -> None:
        if self._catalog_worker is not None and self._catalog_worker.isRunning():
            self._catalog_worker.cancel()

    def _on_catalog_cancelled(self, _catalog_id: str) -> None:
        self._catalog_worker = None
        self._catalog_prog_wrap.setVisible(False)
        self._rebuild_catalog_rows()
        self.status_toast.emit(t("ai.catalog_cancelled"))

    def _on_catalog_done(self, _catalog_id: str, entry: object, error: str) -> None:
        name = self._catalog_downloading_name
        self._catalog_worker = None
        self._catalog_prog_wrap.setVisible(False)
        if error or not isinstance(entry, dict):
            self._rebuild_catalog_rows()
            if not self._shutting_down:
                QMessageBox.warning(
                    self,
                    t("ai.catalog_err_title"),
                    t("ai.catalog_err_body", name=name, err=error or "Unknown error"),
                )
            return
        self._reload_voice_lists()
        entry_id = str(entry.get("id") or "")
        entry_name = str(entry.get("name") or name)
        if entry_id:
            self._select_voice(entry_id, "rvc")
        self.status_toast.emit(t("ai.catalog_applied_toast", name=entry_name))

    @staticmethod
    def _safe_list(loader) -> list[dict]:
        try:
            items = loader()
        except Exception:
            _log.debug("Voice library scan failed.", exc_info=True)
            return []
        return [dict(item) for item in items if isinstance(item, dict)]

    def _rebuild_rvc_rows(self) -> None:
        self._clear_list_layout(self._rvc_list_lay)
        selected = str(self._cfg("ai_voice_selected_rvc", "") or "")
        for entry in self._rvc_voices:
            self._rvc_list_lay.insertWidget(
                self._rvc_list_lay.count() - 1,
                self._build_voice_row(entry, "rvc", entry.get("id") == selected),
            )
        self._rvc_empty.setVisible(not self._rvc_voices)
        self._rvc_scroll.setVisible(bool(self._rvc_voices))

    def _rebuild_clone_rows(self) -> None:
        self._clear_list_layout(self._clone_list_lay)
        selected = str(self._cfg("ai_voice_selected_clone", "") or "")
        for entry in self._clone_refs:
            self._clone_list_lay.insertWidget(
                self._clone_list_lay.count() - 1,
                self._build_voice_row(entry, "clone", entry.get("id") == selected),
            )
        self._clone_empty.setVisible(not self._clone_refs)
        self._clone_scroll.setVisible(bool(self._clone_refs))

    @staticmethod
    def _clear_list_layout(layout: QVBoxLayout) -> None:
        while layout.count() > 1:
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _build_voice_row(self, entry: dict, mode: str, active: bool) -> QWidget:
        row = QFrame()
        row.setObjectName("VoiceRow")
        if active:
            row.setStyleSheet(
                "QFrame#VoiceRow { background-color: #121a15; border: 1px solid #2a4735;"
                " border-radius: 6px; }"
            )
        else:
            row.setStyleSheet(
                "QFrame#VoiceRow { background-color: #202226; border: 1px solid #191b1e;"
                " border-radius: 6px; }"
            )
        lay = QHBoxLayout(row)
        lay.setContentsMargins(10, 6, 8, 6)
        lay.setSpacing(6)

        info = QVBoxLayout()
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(1)
        name = QLabel(str(entry.get("name") or entry.get("id") or ""))
        name.setAlignment(_align())
        name.setStyleSheet(f"color: {_TEXT}; font-size: 12px; font-weight: 700; background: transparent;")
        name.setWordWrap(True)
        if mode == "clone":
            meta_txt = t("ai.clone_meta", dur=f"{float(entry.get('duration_s') or 0.0):.1f}")
        else:
            meta_txt = t("ai.pro_meta", size=f"{float(entry.get('size_mb') or 0.0):.1f}")
        meta = QLabel(ltr(meta_txt))
        meta.setAlignment(_align())
        meta.setStyleSheet(
            f"color: {_MUTED}; font-family: {_MONO_FONT}; font-size: 10px; background: transparent;"
        )
        info.addWidget(name)
        info.addWidget(meta)

        entry_id = str(entry.get("id") or "")
        select_btn = QPushButton(t("ai.row_active") if active else t("ai.row_select"))
        if active:
            select_btn.setObjectName("Accent")
        select_btn.setEnabled(not active)
        select_btn.setMinimumHeight(26)
        select_btn.clicked.connect(lambda _=False, eid=entry_id, m=mode: self._select_voice(eid, m))

        rename_btn = QPushButton(t("ai.row_rename"))
        rename_btn.setObjectName("ExportCard")
        rename_btn.setMinimumHeight(26)
        rename_btn.clicked.connect(
            lambda _=False, eid=entry_id, m=mode, n=str(entry.get("name") or ""): self._rename_voice(
                eid, m, n
            )
        )

        delete_btn = QPushButton(t("ai.row_delete"))
        delete_btn.setObjectName("Danger")
        delete_btn.setMinimumHeight(26)
        delete_btn.clicked.connect(
            lambda _=False, eid=entry_id, m=mode, n=str(entry.get("name") or ""): self._delete_voice(
                eid, m, n
            )
        )

        lay.addLayout(info, 1)
        lay.addWidget(select_btn)
        lay.addWidget(rename_btn)
        lay.addWidget(delete_btn)
        return row

    def _select_voice(self, voice_id: str, mode: str) -> None:
        if mode == "clone":
            self._config["ai_voice_mode"] = "clone"
            self._config["ai_voice_selected_clone"] = voice_id
            entry = next((e for e in self._clone_refs if e.get("id") == voice_id), None)
            self._set_mode_page(1)
        else:
            self._config["ai_voice_mode"] = "rvc"
            self._config["ai_voice_selected_rvc"] = voice_id
            entry = next((e for e in self._rvc_voices if e.get("id") == voice_id), None)
            self._set_mode_page(0)
            if isinstance(entry, dict) and entry.get("catalog_id"):
                sug_pitch = int(entry.get("suggested_pitch", 0) or 0)
                if self._pitch_slider.value() != sug_pitch:
                    self._pitch_slider.blockSignals(True)
                    self._pitch_slider.setValue(sug_pitch)
                    self._pitch_slider.blockSignals(False)
                    self._config["ai_voice_pitch"] = sug_pitch
                    self._render_pitch()
        self._active_voice_label = str((entry or {}).get("name") or "")
        self._persist()
        self._rebuild_rvc_rows()
        self._rebuild_clone_rows()
        self._set_status("ai.voice_selected", name=self._active_voice_label)
        if self._live_active:
            self.status_toast.emit(t("ai.switching_voice"))
            self._stop_live()
            self._set_live_checked(True)
            self._start_live()
        else:
            self.live_state_changed.emit(False, self._active_voice_label)

    def _rename_voice(self, voice_id: str, mode: str, current_name: str) -> None:
        new_name, ok = QInputDialog.getText(
            self, t("ai.rename_title"), t("ai.rename_prompt"), text=current_name
        )
        if not ok:
            return
        clean = str(new_name or "").strip()
        if not clean:
            QMessageBox.information(self, t("ai.rename_title"), t("ai.rename_empty"))
            return
        try:
            if mode == "clone":
                ai_runtime.rename_clone_reference(voice_id, clean)
            else:
                ai_runtime.rename_rvc_voice(voice_id, clean)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, t("ai.err_library_title"), str(exc))
            return
        self._reload_voice_lists()

    def _delete_voice(self, voice_id: str, mode: str, name: str) -> None:
        answer = QMessageBox.question(
            self,
            t("ai.delete_confirm_title"),
            t("ai.delete_confirm_body", name=name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            if mode == "clone":
                ai_runtime.delete_clone_reference(voice_id)
                if str(self._cfg("ai_voice_selected_clone", "")) == voice_id:
                    self._config["ai_voice_selected_clone"] = ""
            else:
                ai_runtime.delete_rvc_voice(voice_id)
                if str(self._cfg("ai_voice_selected_rvc", "")) == voice_id:
                    self._config["ai_voice_selected_rvc"] = ""
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, t("ai.err_library_title"), str(exc))
            return
        self._persist()
        self._reload_voice_lists()

    def _browse_import(self, kind: str) -> None:
        if kind == "clone":
            caption = t("ai.clone_upload_title")
            pattern = t("ai.filter_audio")
        else:
            caption = t("ai.pro_import_title")
            pattern = t("ai.filter_rvc")
        selected, _filter = QFileDialog.getOpenFileName(self, caption, str(Path.home()), pattern)
        if selected:
            self._import_voice_files([selected], kind)

    def _import_voice_files(self, files: list[str], kind: str) -> None:
        if self._import_worker is not None and self._import_worker.isRunning():
            self.status_toast.emit(t("ai.import_busy"))
            return
        if not files:
            return
        src = Path(str(files[0]))
        if not src.is_file():
            return
        if kind == "clone":
            self._open_clone_prep(src, default_name=src.stem)
            return
        self._start_voice_import(kind, src, "")

    def _open_clone_prep(self, src: Path, default_name: str = "") -> None:
        if self._import_worker is not None and self._import_worker.isRunning():
            self.status_toast.emit(t("ai.import_busy"))
            return
        from clone_prep_dialog import ClonePrepDialog
        from PySide6.QtWidgets import QDialog

        dlg = ClonePrepDialog(
            src,
            injector=self._injector,
            default_name=default_name or src.stem,
            parent=self,
        )
        try:
            from ui import ensure_on_screen

            ensure_on_screen(dlg)
        except Exception:
            pass
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.result_wav:
            return
        self._start_voice_import("clone", dlg.result_wav, dlg.result_name, cleanup_src=True)

    def _start_voice_import(
        self, kind: str, src: Path, display_name: str = "", *, cleanup_src: bool = False
    ) -> None:
        self._set_status("ai.import_running", name=display_name or src.name)
        worker = _VoiceImportWorker(kind, src, display_name, self, cleanup_src=cleanup_src)
        worker.done.connect(self._on_import_done)
        worker.finished.connect(worker.deleteLater)
        self._import_worker = worker
        worker.start()

    def _on_import_done(self, kind: str, entry, error: str) -> None:
        self._import_worker = None
        if self._shutting_down:
            return
        if error or not isinstance(entry, dict):
            QMessageBox.warning(
                self, t("ai.err_import_title"), t("ai.import_failed", err=error or "?")
            )
            return
        self._reload_voice_lists()
        name = str(entry.get("name") or "")
        if kind == "clone":
            self._config["ai_voice_mode"] = "clone"
            self._config["ai_voice_selected_clone"] = str(entry.get("id") or "")
            self._set_mode_page(1)
            self.status_toast.emit(t("ai.clone_imported", name=name))
        else:
            self._config["ai_voice_mode"] = "rvc"
            self._config["ai_voice_selected_rvc"] = str(entry.get("id") or "")
            self._set_mode_page(0)
            self.status_toast.emit(t("ai.import_done", name=name))
        self._active_voice_label = name
        self._persist()
        self._rebuild_rvc_rows()
        self._rebuild_clone_rows()

    def _clone_from_library_clip(self) -> None:
        clip = self._clip_by_id(self._clone_source_combo.currentData())
        if clip is None:
            self.status_toast.emit(t("ai.clipclone_need_clips"))
            return
        wav = self._clip_path(clip)
        if wav is None:
            self.status_toast.emit(t("ai.err_clip_missing"))
            return
        self._open_clone_prep(wav, default_name=clip.name)

    def _set_mode_page(self, index: int) -> None:
        index = 0 if int(index) <= 0 else 1
        self._mode_stack.setCurrentIndex(index)
        self._mode_pro_btn.setChecked(index == 0)
        self._mode_clone_btn.setChecked(index == 1)
        if index == 1:
            self._config["ai_voice_mode"] = "clone"
        else:
            self._config["ai_voice_mode"] = "rvc"
        self._schedule_persist()

    # ------------------------------------------------------------------
    # clip lists (offline clone + clone-from-clips)
    # ------------------------------------------------------------------
    def refresh_clips(self) -> None:
        """Repopulate both clip dropdowns from MainWindow's live clip list."""
        self._refresh_clip_combo(self._clip_combo)
        self._refresh_clip_combo(self._clone_source_combo)

    def _current_clips(self) -> list[ClipEntry]:
        try:
            clips = self._clips_provider()
        except Exception:
            _log.debug("Clip provider failed.", exc_info=True)
            return []
        return list(clips or [])

    def _refresh_clip_combo(self, combo: QComboBox) -> None:
        previous = combo.currentData()
        clips = self._current_clips()
        combo.blockSignals(True)
        combo.clear()
        if not clips:
            combo.addItem(t("ai.clipclone_need_clips"), None)
        else:
            for clip in clips:
                combo.addItem(str(clip.name), clip.id)
            idx = combo.findData(previous)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.blockSignals(False)
        combo.setEnabled(bool(clips))
        self._clipclone_btn.setEnabled(bool(clips))
        self._clone_source_btn.setEnabled(bool(clips))

    def _clip_by_id(self, clip_id) -> Optional[ClipEntry]:
        if not clip_id:
            return None
        return next((c for c in self._current_clips() if c.id == clip_id), None)

    @staticmethod
    def _clip_path(clip: ClipEntry) -> Optional[Path]:
        try:
            path = resolve_clip_path(clip.file)
        except Exception:
            return None
        return path if path.is_file() else None

    def clone_clip_entry(self, clip: ClipEntry) -> None:
        """Preselect an existing ClipMic clip for offline AI voice conversion."""
        if clip is None:
            return
        index = self._clip_combo.findData(clip.id)
        if index < 0:
            self.refresh_clips()
            index = self._clip_combo.findData(clip.id)
        if index >= 0:
            self._clip_combo.setCurrentIndex(index)
        self._scroll.ensureWidgetVisible(self._clip_combo, 0, 60)
        self._set_status("ai.clone_preselect", name=str(clip.name))

    def _clone_selected_clip(self) -> None:
        clip = self._clip_by_id(self._clip_combo.currentData())
        if clip is None:
            self.status_toast.emit(t("ai.clipclone_need_clips"))
            return
        src = self._clip_path(clip)
        if src is None:
            self.status_toast.emit(t("ai.err_clip_missing"))
            return
        self._start_clip_conversion(src, str(clip.name), is_temp_source=False)

    def _browse_test_clip_file(self) -> None:
        selected, _flt = QFileDialog.getOpenFileName(
            self, t("ai.clipclone_pick_title"), str(Path.home()), t("ai.filter_audio")
        )
        if selected:
            self._on_test_files_dropped([selected])

    def _on_test_files_dropped(self, files: list[str]) -> None:
        if not files:
            return
        src = Path(str(files[0]))
        if not src.is_file():
            return
        if self._clip_decode_worker is not None and self._clip_decode_worker.isRunning():
            self.status_toast.emit(t("ai.import_busy"))
            return
        if not self._check_ready_for_conversion():
            return
        self._set_convert_busy(True)
        self._set_status("ai.clipclone_decoding", name=src.name)
        tmp_wav = paths.temp_dir() / f"ai_test_src_{uuid.uuid4().hex[:8]}.wav"
        worker = _ClipDecodeWorker(src, tmp_wav, src.stem, self)
        worker.done.connect(self._on_test_file_decoded)
        worker.finished.connect(worker.deleteLater)
        self._clip_decode_worker = worker
        worker.start()

    def _on_test_file_decoded(self, wav_str: str, display_name: str, error: str) -> None:
        self._clip_decode_worker = None
        if self._shutting_down:
            return
        if error or not wav_str or not Path(wav_str).is_file():
            self._set_convert_busy(False)
            QMessageBox.warning(
                self, t("ai.err_clone_title"), t("ai.clipclone_failed", err=error or "decode error")
            )
            return
        self._start_clip_conversion(Path(wav_str), display_name, is_temp_source=True)

    def _reconvert_last_clip(self) -> None:
        if self._test_source_wav is None or not self._test_source_wav.is_file():
            self.status_toast.emit(t("ai.err_clip_missing"))
            return
        self._start_clip_conversion(
            self._test_source_wav,
            self._test_clip_name or self._test_source_wav.stem,
            is_temp_source=self._test_source_is_temp,
            keep_existing_source=True,
        )

    def _check_ready_for_conversion(self) -> bool:
        if not (self._pack_installed or self._detect_pack_installed()):
            QMessageBox.information(
                self, t("ai.err_pack_missing_title"), t("ai.err_pack_missing_body")
            )
            return False
        if self._selected_voice() is None:
            QMessageBox.information(self, t("ai.err_no_voice_title"), t("ai.err_no_voice_body"))
            return False
        return True

    def _set_convert_busy(self, busy: bool) -> None:
        has_clips = bool(self._current_clips())
        self._clipclone_btn.setEnabled((not busy) and has_clips)
        self._clipclone_btn.setText(t("ai.clipclone_running") if busy else t("ai.clipclone_btn"))
        self._clipfile_btn.setEnabled(not busy)
        self._clipfile_drop.setEnabled(not busy)
        self._test_reconvert_btn.setEnabled((not busy) and self._test_source_wav is not None)

    def _start_clip_conversion(
        self,
        src: Path,
        clip_name: str,
        *,
        is_temp_source: bool = False,
        keep_existing_source: bool = False,
    ) -> None:
        if not self._check_ready_for_conversion():
            if is_temp_source and not keep_existing_source:
                try:
                    src.unlink(missing_ok=True)
                except OSError:
                    pass
            return
        selected = self._selected_voice()
        if selected is None:
            return
        mode, voice_path, index_path, voice_label = selected

        self._stop_test_preview()
        if not keep_existing_source:
            if (
                self._test_source_is_temp
                and self._test_source_wav is not None
                and self._test_source_wav != src
            ):
                try:
                    self._test_source_wav.unlink(missing_ok=True)
                except OSError:
                    pass
            self._test_source_wav = Path(src)
            self._test_source_is_temp = bool(is_temp_source)

        self._test_clip_name = str(clip_name)
        self._test_voice_label = str(voice_label or "")
        dst = paths.temp_dir() / f"ai_voice_{uuid.uuid4().hex[:8]}.wav"
        self._converting_clip_name = str(clip_name)
        self._set_convert_busy(True)
        self._set_status("ai.clipclone_running")
        client = self._ensure_client()
        client.convert_clip_async(
            Path(src),
            dst,
            mode,
            Path(voice_path),
            index_path=index_path,
            params=self._params(),
            on_done=lambda ok, detail: self._convert_done.emit(
                bool(ok), str(detail), self._converting_clip_name
            ),
        )

    def _on_convert_done(self, ok: bool, detail: str, clip_name: str) -> None:
        if self._shutting_down:
            return
        self._set_convert_busy(False)
        if not ok:
            self._set_status_raw(detail)
            QMessageBox.warning(
                self, t("ai.err_clone_title"), t("ai.clipclone_failed", err=detail)
            )
            return
        dst = Path(detail)
        if not dst.is_file():
            return
        prev_res = self._test_result_wav
        self._test_result_wav = dst
        if prev_res is not None and prev_res != dst:
            try:
                prev_res.unlink(missing_ok=True)
            except OSError:
                pass
        self._test_clip_name = str(clip_name or self._test_clip_name)
        voice_lbl = self._test_voice_label or self._active_voice_label or "AI"
        self._test_result_lbl.setText(
            t("ai.clipclone_ready_label", clip=self._test_clip_name, voice=voice_lbl)
        )
        self._test_save_btn.setEnabled(callable(self._on_clip_cloned))
        self._test_save_btn.setText(t("ai.clipclone_save_btn"))
        self._test_result_bar.setVisible(True)
        self._sync_test_preview_buttons()
        self._set_status("ai.clipclone_preview_ready", name=self._test_clip_name)
        self.status_toast.emit(t("ai.clipclone_preview_ready", name=self._test_clip_name))
        # Auto-play converted result so the user hears the voice right away.
        self._toggle_test_preview("ai")

    def _toggle_test_preview(self, kind: str) -> None:
        if self._test_preview_kind == kind:
            self._stop_test_preview()
            return
        target = self._test_result_wav if kind == "ai" else self._test_source_wav
        if target is None or not target.is_file():
            self.status_toast.emit(t("ai.err_clip_missing"))
            return
        play_wav = getattr(self._injector, "play_wav", None)
        if not callable(play_wav):
            return
        self._stop_test_preview()
        self._test_preview_gen += 1
        gen = self._test_preview_gen
        self._test_preview_kind = kind
        self._sync_test_preview_buttons()
        try:
            started = play_wav(
                target,
                volume=1.0,
                send_to_mic=False,
                monitor_enabled=True,
                start_sec=0.0,
                on_done=lambda g=gen: self._test_preview_done.emit(g),
            )
            if started is False:
                self._test_preview_kind = ""
                self._sync_test_preview_buttons()
        except Exception as exc:  # noqa: BLE001
            _log.warning("Test clip preview playback failed: %s", exc)
            self._test_preview_kind = ""
            self._sync_test_preview_buttons()

    def _on_test_preview_done(self, gen: int) -> None:
        if self._shutting_down or gen != self._test_preview_gen:
            return
        self._test_preview_kind = ""
        self._sync_test_preview_buttons()

    def _stop_test_preview(self) -> None:
        was = bool(self._test_preview_kind)
        self._test_preview_kind = ""
        self._test_preview_gen += 1
        if was and self._injector is not None:
            stop = getattr(self._injector, "stop", None)
            if callable(stop):
                try:
                    stop()
                except Exception:
                    pass
        self._sync_test_preview_buttons()

    def _sync_test_preview_buttons(self) -> None:
        ai_playing = self._test_preview_kind == "ai"
        orig_playing = self._test_preview_kind == "orig"
        self._test_play_ai_btn.setText(
            t("common.stop") if ai_playing else t("ai.clipclone_play_ai_btn")
        )
        self._test_play_ai_btn.setIcon(
            _icon("stop" if ai_playing else "play", "#f28c8c" if ai_playing else _GREEN, 12)
        )
        self._test_play_orig_btn.setText(
            t("common.stop") if orig_playing else t("ai.clipclone_play_orig_btn")
        )
        self._test_play_orig_btn.setIcon(
            _icon("stop" if orig_playing else "play", "#f28c8c" if orig_playing else _TEXT, 12)
        )
        self._test_play_orig_btn.setEnabled(
            self._test_source_wav is not None and self._test_source_wav.is_file()
        )
        self._test_play_ai_btn.setEnabled(
            self._test_result_wav is not None and self._test_result_wav.is_file()
        )

    def _save_test_result_to_soundboard(self) -> None:
        dst = self._test_result_wav
        if dst is None or not dst.is_file() or not callable(self._on_clip_cloned):
            return
        voice_lbl = self._test_voice_label or self._active_voice_label
        base = self._test_clip_name or t("ai.cloned_default_name")
        display_name = f"{base} ({voice_lbl})" if voice_lbl else t("ai.cloned_name", name=base)
        try:
            self._on_clip_cloned(dst, display_name)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, t("ai.err_clone_title"), str(exc))
            return
        self._test_save_btn.setEnabled(False)
        self._test_save_btn.setText(t("ai.clipclone_saved_btn"))
        self._set_status("ai.clipclone_done", name=display_name)
        self.status_toast.emit(t("ai.clipclone_done", name=display_name))

    # ------------------------------------------------------------------
    # tuning handlers
    # ------------------------------------------------------------------
    def _on_pitch_changed(self, value: int) -> None:
        self._config["ai_voice_pitch"] = int(value)
        self._render_pitch()
        self._schedule_persist()

    def _render_pitch(self) -> None:
        value = int(self._pitch_slider.value())
        self._pitch_val.setText(ltr(f"{value:+d} st"))
        for chip_value, chip in self._pitch_chips.items():
            chip.setChecked(chip_value == value)

    def _on_vad_changed(self, value: int) -> None:
        threshold = round(int(value) / 100.0, 2)
        self._config["ai_voice_vad_threshold"] = threshold
        self._render_vad()
        self._schedule_persist()

    def _render_vad(self) -> None:
        threshold = round(int(self._vad_slider.value()) / 100.0, 2)
        self._vad_val.setText(ltr(f"{threshold:.2f}"))

    def _on_index_changed(self, value: int) -> None:
        self._config["ai_voice_index_rate"] = round(int(value) / 100.0, 2)
        self._render_index()
        self._schedule_persist()

    def _render_index(self) -> None:
        self._index_val.setText(ltr(f"{int(self._index_slider.value())}%"))

    def _on_diffusion_changed(self, value: int) -> None:
        self._config["ai_voice_diffusion_steps"] = int(value)
        self._schedule_persist()

    def _on_f0_changed(self, _index: int) -> None:
        self._config["ai_voice_f0_method"] = str(self._f0_combo.currentData() or "fcpe")
        self._config["ai_voice_f0_manual"] = True
        self._schedule_persist()

    def _on_preset_changed(self, _index: int) -> None:
        preset = str(self._perf_combo.currentData() or "auto")
        self._config["ai_voice_preset"] = preset
        self._config["ai_voice_f0_manual"] = False
        resolved = ai_runtime.preset_params(preset, self._gpu)
        self._config["ai_voice_f0_method"] = str(resolved.get("f0_method") or "fcpe")
        self._config["ai_voice_diffusion_steps"] = int(resolved.get("diffusion_steps") or 6)
        f0_idx = self._f0_combo.findData(self._config["ai_voice_f0_method"])
        if f0_idx >= 0:
            self._f0_combo.blockSignals(True)
            self._f0_combo.setCurrentIndex(f0_idx)
            self._f0_combo.blockSignals(False)
        self._diff_spin.blockSignals(True)
        self._diff_spin.setValue(self._config["ai_voice_diffusion_steps"])
        self._diff_spin.blockSignals(False)
        self._persist()
        self._push_live_params()
        self._render_telemetry()

    def _on_advanced_toggled(self, expanded: bool) -> None:
        self._advanced.setVisible(bool(expanded))
        self._advanced_btn.setIcon(
            _icon("chevron_down" if expanded else "chevron_right", _MUTED, 13)
        )

    # ------------------------------------------------------------------
    # status helpers
    # ------------------------------------------------------------------
    def _set_status(self, key: str, **kwargs) -> None:
        self._status_key = str(key)
        self._status_kwargs = dict(kwargs)
        self._status_lbl.setText(t(key, **kwargs))

    def _set_status_raw(self, text: str) -> None:
        self._status_key = None
        self._status_kwargs = {}
        self._status_lbl.setText(str(text or ""))

    # ------------------------------------------------------------------
    # i18n
    # ------------------------------------------------------------------
    def retranslate_ui(self) -> None:
        """Re-apply every localized label; safe to call on a live language switch."""
        self.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft if is_rtl() else Qt.LayoutDirection.LeftToRight
        )
        self._apo_banner_lbl.setText(t("ai.apo_banner_text"))
        self._apo_banner_btn.setText(t("ai.apo_banner_btn"))
        self._apo_banner_btn.setToolTip(t("ai.apo_banner_tooltip"))

        self._setup_title.setText(t("ai.setup_title"))
        self._setup_desc.setText(t("ai.setup_desc"))
        self._setup_size_lbl.setText(
            t("ai.setup_size", path=ltr(str(paths.ai_dir())))
        )
        self._install_btn.setText(t("ai.setup_install_btn"))
        self._install_btn.setToolTip(t("ai.setup_install_tooltip"))
        self._install_cancel_btn.setText(t("ai.common_cancel"))
        self._hint_lbl.setText(t("ai.setup_needed_hint"))

        self._hk_lbl.setText(t("ai.hotkey_label"))
        self._hotkey_btn.setToolTip(t("ai.hotkey_tooltip"))
        self._monitor_chk.setText(t("ai.monitor_chk"))
        self._monitor_chk.setToolTip(t("ai.monitor_tooltip"))
        self._monitor_slider.setToolTip(t("ai.monitor_tooltip"))
        self._monitor_val.setText(ltr(f"{self._monitor_slider.value()}%"))
        self._telemetry.setToolTip(t("ai.telemetry_tooltip"))
        self._update_live_state_ui()
        if self._status_key is not None:
            self._status_lbl.setText(t(self._status_key, **self._status_kwargs))

        self._mode_pro_btn.setText(t("ai.mode_pro"))
        self._mode_clone_btn.setText(t("ai.mode_clone"))
        self._tips_btn.setText(t("ai.tips_btn"))
        self._tips_btn.setToolTip(t("ai.tips_tooltip"))
        self._tips_lbl.setText(t("ai.tips_body"))
        self._tips_lbl.setAlignment(_align())
        self._rvc_drop.set_hint(t("ai.pro_drop_hint"))
        self._rvc_import_btn.setText(t("ai.pro_import_btn"))
        self._catalog_toggle_btn.setText(
            t("ai.catalog_btn", count=len(ai_runtime.COMMUNITY_RVC_VOICES))
        )
        self._catalog_toggle_btn.setToolTip(t("ai.catalog_btn_tooltip"))
        for cat_key, btn in self._catalog_cat_btns.items():
            btn.setText(t(f"ai.catalog_cat_{cat_key}"))
        self._catalog_search.setPlaceholderText(t("ai.catalog_search_ph"))
        self._catalog_cancel_btn.setText(t("ai.common_cancel"))
        self._catalog_empty.setText(t("ai.catalog_empty"))
        self._rvc_empty.setText(t("ai.pro_empty"))
        self._clone_drop.set_hint(t("ai.clone_drop_hint"))
        self._clone_upload_btn.setText(t("ai.clone_upload_btn"))
        self._clone_from_lbl.setText(t("ai.clone_from_clips"))
        self._clone_source_combo.setToolTip(t("ai.clone_from_clips_tooltip"))
        self._clone_source_btn.setText(t("ai.clone_from_btn"))
        self._clone_source_btn.setToolTip(t("ai.clone_from_clips_tooltip"))
        self._clone_empty.setText(t("ai.clone_empty"))

        self._tuning_title.setText(t("ai.tuning_title"))
        self._pitch_lbl.setText(t("ai.pitch_label"))
        self._pitch_slider.setToolTip(t("ai.pitch_tooltip"))
        self._render_pitch()
        self._vad_lbl.setText(t("ai.vad_label"))
        self._vad_slider.setToolTip(t("ai.vad_tooltip"))
        self._render_vad()
        self._perf_lbl.setText(t("ai.preset_label"))
        self._perf_combo.setToolTip(t("ai.preset_tooltip"))
        for idx in range(self._perf_combo.count()):
            key = str(self._perf_combo.itemData(idx) or "auto")
            self._perf_combo.setItemText(idx, _preset_label(key))

        self._clipclone_title.setText(t("ai.clipclone_title"))
        self._clipclone_desc.setText(t("ai.clipclone_desc"))
        self._clip_combo.setToolTip(t("ai.clipclone_tooltip"))
        self._clipclone_btn.setText(t("ai.clipclone_btn"))
        self._clipclone_btn.setToolTip(t("ai.clipclone_tooltip"))
        self._clipfile_drop.set_hint(t("ai.clipclone_drop_hint"))
        self._clipfile_btn.setText(t("ai.clipclone_pick_btn"))
        self._clipfile_btn.setToolTip(t("ai.clipclone_pick_tooltip"))
        self._test_reconvert_btn.setText(t("ai.clipclone_reconvert_btn"))
        self._test_reconvert_btn.setToolTip(t("ai.clipclone_reconvert_tooltip"))
        if self._test_save_btn.isEnabled():
            self._test_save_btn.setText(t("ai.clipclone_save_btn"))
        else:
            self._test_save_btn.setText(t("ai.clipclone_saved_btn"))
        self._sync_test_preview_buttons()

        self._advanced_btn.setText(t("ai.advanced"))
        self._f0_lbl.setText(t("ai.f0_label"))
        f0_items = (("ai.f0_fcpe", "fcpe"), ("ai.f0_rmvpe", "rmvpe"))
        for idx, (key, value) in enumerate(f0_items):
            if idx < self._f0_combo.count():
                self._f0_combo.setItemText(idx, t(key))
            else:
                self._f0_combo.addItem(t(key), value)
        self._index_lbl.setText(t("ai.index_label"))
        self._index_slider.setToolTip(t("ai.index_tooltip"))
        self._render_index()
        self._diff_lbl.setText(t("ai.diffusion_label"))
        self._diff_spin.setToolTip(t("ai.diffusion_tooltip"))
        self._uninstall_btn.setText(t("ai.uninstall_btn"))
        self._uninstall_btn.setToolTip(t("ai.uninstall_confirm_title"))

        self._render_gpu_info()
        self._render_telemetry()
        self._rebuild_rvc_rows()
        self._rebuild_clone_rows()
        self._rebuild_catalog_rows()
        self._refresh_clip_combo(self._clip_combo)
        self._refresh_clip_combo(self._clone_source_combo)

    # ------------------------------------------------------------------
    # teardown
    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        """Stop live voice, cancel installs, and release the AI worker process."""
        self._shutting_down = True
        self._persist_timer.stop()
        self._stop_test_preview()
        self._set_live_checked(False)
        self._live_active = False

        decode_w = self._clip_decode_worker
        if decode_w is not None and decode_w.isRunning():
            decode_w.wait(2500)
        self._clip_decode_worker = None
        for tmp_p, is_tmp in (
            (self._test_result_wav, True),
            (self._test_source_wav, self._test_source_is_temp),
        ):
            if is_tmp and tmp_p is not None:
                try:
                    tmp_p.unlink(missing_ok=True)
                except OSError:
                    pass
        self._test_result_wav = None
        self._test_source_wav = None
        self._test_source_is_temp = False

        install = self._install_worker
        if install is not None and install.isRunning():
            install.cancel()
            install.wait(2500)
        self._install_worker = None

        uninstall = self._uninstall_worker
        if uninstall is not None and uninstall.isRunning():
            uninstall.wait(2500)
        self._uninstall_worker = None

        client = self._client
        self._client = None
        if client is not None:
            try:
                client.stop_live()
            except Exception:
                pass
            try:
                client.shutdown()
            except Exception:
                _log.debug("AI voice client shutdown failed.", exc_info=True)

        live = self._live_worker
        if live is not None and live.isRunning():
            live.wait(2000)
        self._live_worker = None

        imports = self._import_worker
        if imports is not None and imports.isRunning():
            imports.wait(1500)
        self._import_worker = None

        cat_dl = self._catalog_worker
        if cat_dl is not None and cat_dl.isRunning():
            cat_dl.cancel()
            cat_dl.wait(2000)
        self._catalog_worker = None

        gpu = self._gpu_worker
        if gpu is not None and gpu.isRunning():
            gpu.wait(1500)
        self._gpu_worker = None
