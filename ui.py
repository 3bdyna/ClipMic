from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import gc
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QByteArray, QEvent, QObject, QPointF, QRectF, QSize, Qt, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QPixmapCache
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QProxyStyle,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QStyle,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

import paths
import updater
from audio_buffer import (
    BackgroundAudioController,
    CaptureSnapshot,
    ChannelClip,
    delete_snapshot_bundle,
    list_loopback_devices,
    load_snapshot_bundle,
    save_snapshot_bundle,
    update_snapshot_selected_keys,
)
from effects import (
    DEFAULT_PARAMS,
    QUICK_PICK_IDS,
    SUPPORTED_AUDIO_EXTS,
    SUPPORTED_MEDIA_EXTS,
    SUPPORTED_VIDEO_EXTS,
    add_library_effect,
    available_library_effects,
    compute_waveform_peaks,
    decode_audio_to_wav,
    delete_effect,
    export_wav_to_mp3,
    is_supported_audio_file,
    is_video_file,
    load_effects,
    make_preview_sample_wav,
    normalize_params,
    probe_wav_duration,
    process_clip,
    read_wav,
    resolve_effect_filter,
    restore_default_effects,
    sanitize_filename,
    upsert_effect,
    write_wav,
)
from native.directmic import apo_setup
from hotkeys import (
    DEFAULT_BUFFER_SECONDS,
    DEFAULT_FAST_CLIP_SECONDS,
    MAX_BUFFER_SECONDS,
    MAX_FAST_CLIP_SECONDS,
    MIN_BUFFER_SECONDS,
    MIN_FAST_CLIP_SECONDS,
    ClipEntry,
    clamp_bg_mute_percent,
    clamp_buffer_seconds,
    clamp_fast_clip_seconds,
    parse_hotkey,
    resolve_clip_path,
    save_config,
)
from i18n import get_lang, is_rtl, localize_effect_name, ltr, set_lang, t
from mic_inject import MicInjector, list_microphones
from voice_changer_ui import VoiceChangerWidget, live_dot_icon

# Tactile Field-Recorder / Hardware Audio Deck Design Tokens
_MONO_FONT = '"IBM Plex Mono", "Cascadia Mono", Consolas, monospace'
_UI_FONT = '"Inter", "Segoe UI Variable", "Segoe UI", sans-serif'

_SVG_PATHS: dict[str, str] = {
    "sliders": (
        '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="2" y1="14" x2="6" y2="14"/><line x1="10" y1="8" x2="14" y2="8"/>'
        '<line x1="18" y1="16" x2="22" y2="16"/>'
    ),
    "scissors": (
        '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/>'
        '<line x1="20" y1="4" x2="8.12" y2="15.88"/>'
        '<line x1="14.47" y1="14.48" x2="20" y2="20"/>'
        '<line x1="8.12" y1="8.12" x2="12" y2="12"/>'
    ),
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2"/>',
    "play": '<polygon points="6 4 20 12 6 20 6 4"/>',
    "refresh": (
        '<polyline points="23 4 23 10 17 10"/>'
        '<path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>'
    ),
    "chevron_down": '<polyline points="6 9 12 15 18 9"/>',
    "chevron_right": '<polyline points="9 18 15 12 9 6"/>',
    "chevron_left": '<polyline points="15 18 9 12 15 6"/>',
    "download": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>'
    ),
    "upload": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>'
    ),
    "speaker": (
        '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>'
        '<path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>'
        '<path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>'
    ),
    "speaker_mute": (
        '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>'
        '<line x1="23" y1="9" x2="17" y2="15"/>'
        '<line x1="17" y1="9" x2="23" y2="15"/>'
    ),
    "mic": (
        '<path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>'
        '<path d="M19 10v2a7 7 0 0 1-14 0v-2"/>'
        '<line x1="12" y1="19" x2="12" y2="23"/><line x1="8" y1="23" x2="16" y2="23"/>'
    ),
    "loop": (
        '<polyline points="17 1 21 5 17 9"/>'
        '<path d="M3 11V9a4 4 0 0 1 4-4h14"/>'
        '<polyline points="7 23 3 19 7 15"/>'
        '<path d="M21 13v2a4 4 0 0 1-4 4H3"/>'
    ),
    "edit": (
        '<path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/>'
        '<path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"/>'
    ),
    "close": '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>',
}

_SVG_ICON_CACHE: dict[tuple[str, str, int], QIcon] = {}


def _svg_icon(name: str, color: str = "#f2f3f5", size: int = 14) -> QIcon:
    """Render a crisp uniform-stroke (stroke-width=2) inline SVG into a cached HiDPI QIcon."""
    key = (name, color, size)
    cached = _SVG_ICON_CACHE.get(key)
    if cached is not None:
        return cached
    body = _SVG_PATHS.get(name, "")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    )
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    dpr = 2.0
    px = max(1, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(p, QRectF(0, 0, size, size))
    p.end()
    icon = QIcon(pm)
    _SVG_ICON_CACHE[key] = icon
    return icon


DARK_QSS = f"""
QWidget {{
    background-color: #25272b;
    color: #f2f3f5;
    font-family: {_UI_FONT};
    font-size: 13px;
}}
QLabel, QCheckBox {{
    background-color: transparent;
}}
QCheckBox {{
    spacing: 7px;
    color: #b4b9c2;
}}
QCheckBox:hover {{
    color: #f2f3f5;
}}
QCheckBox:focus {{
    color: #f2f3f5;
}}
QFrame#Card {{
    background-color: #2e3136;
    border: 1px solid #191b1e;
    border-top: 1px solid #3c4047;
    border-bottom: 2px solid #181a1d;
    border-radius: 8px;
}}
QFrame#Divider {{
    background-color: #191b1e;
    border: none;
    min-height: 1px;
    max-height: 1px;
}}
QFrame#StatusBadge {{
    background-color: #121a15;
    border: 1px solid #2a4735;
    border-radius: 5px;
}}
QFrame#OledStrip, QFrame#OledReadout {{
    background-color: #141618;
    border: 1px solid #191b1e;
    border-radius: 5px;
}}
QFrame#SegmentedControl {{
    background-color: #141618;
    border: 1px solid #191b1e;
    border-radius: 5px;
}}
QFrame#FooterStrip {{
    background-color: #202226;
    border-top: 1px solid #191b1e;
    border-left: none;
    border-right: none;
    border-bottom: none;
}}
QPushButton#SectionToggle {{
    background-color: transparent;
    color: #848a94;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 4px 8px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.6px;
}}
QPushButton#SectionToggle:hover {{
    background-color: #2e3136;
    border-color: #191b1e;
    color: #f2f3f5;
}}
QPushButton#SectionToggle:focus {{
    border: 2px solid #ff8659;
}}
QFrame#EmptyStateCard {{
    background-color: #202226;
    border: 1px dashed #4d525c;
    border-radius: 8px;
}}
QPushButton {{
    background-color: #3a3e45;
    color: #f2f3f5;
    border: 1px solid #191b1e;
    border-top: 1px solid #4e535c;
    border-bottom: 2px solid #181a1d;
    border-radius: 5px;
    padding: 6px 12px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: #454a52;
    border-top: 1px solid #595f69;
}}
QPushButton:pressed {{
    background-color: #32363c;
    border-top: 1px solid #191b1e;
    border-bottom: 1px solid #181a1d;
    padding-top: 7px;
    padding-bottom: 5px;
}}
QPushButton:focus {{
    border: 2px solid #ff8659;
}}
QPushButton:disabled {{
    color: #848a94;
    background-color: #2a2d32;
    border: 1px solid #191b1e;
}}
QPushButton#Primary {{
    background-color: #ff6229;
    border: 1px solid #b83d10;
    border-top: 1px solid #ff9a75;
    border-bottom: 3px solid #8a2c0a;
    color: #121212;
    font-weight: 700;
}}
QPushButton#Primary:hover {{
    background-color: #ff7542;
    border-top: 1px solid #ffae8f;
}}
QPushButton#Primary:pressed {{
    background-color: #e85620;
    border-top: 1px solid #b83d10;
    border-bottom: 1px solid #8a2c0a;
    padding-top: 8px;
    padding-bottom: 5px;
}}
QPushButton#Primary:focus {{
    border: 2px solid #ff8659;
}}
QPushButton#KeycapBtn {{
    background-color: #141618;
    color: #f2f3f5;
    border: 1px solid #191b1e;
    border-bottom: 2px solid #0e1012;
    border-radius: 5px;
    padding: 5px 10px;
    font-family: {_MONO_FONT};
    font-size: 12px;
    font-weight: 600;
}}
QPushButton#KeycapBtn:hover {{
    background-color: #1b1e21;
    border-color: #4d525c;
}}
QPushButton#KeycapBtn:pressed {{
    background-color: #101214;
    padding-top: 6px;
    padding-bottom: 4px;
}}
QPushButton#KeycapBtn:focus {{
    border: 2px solid #ff8659;
}}
QPushButton#Accent {{
    background-color: #121a15;
    border: 1px solid #2a4735;
    border-top: 1px solid #365a44;
    border-bottom: 2px solid #0d1410;
    color: #65d692;
}}
QPushButton#Accent:hover {{
    background-color: #18241d;
    border-color: #3a634a;
    color: #7ee3a6;
}}
QPushButton#Accent:pressed {{
    background-color: #0f1612;
    padding-top: 7px;
    padding-bottom: 5px;
}}
QPushButton#Danger {{
    background-color: #2a1818;
    border: 1px solid #592b2b;
    border-top: 1px solid #6e3636;
    border-bottom: 2px solid #1a0f0f;
    color: #f28c8c;
}}
QPushButton#Danger:hover {{
    background-color: #361e1e;
    border-color: #753939;
    color: #f7a6a6;
}}
QPushButton#Danger:pressed {{
    background-color: #221313;
    padding-top: 7px;
    padding-bottom: 5px;
}}
QPushButton#StopIdle, QPushButton#StopIdle:disabled {{
    background-color: transparent;
    border: 1px dashed #4d525c;
    color: #848a94;
    font-weight: 600;
}}
QPushButton#ExportCard {{
    background-color: #2e3136;
    color: #b4b9c2;
    border: 1px solid #191b1e;
    border-top: 1px solid #3c4047;
    border-bottom: 2px solid #181a1d;
    border-radius: 5px;
    padding: 4px 10px;
    font-family: {_MONO_FONT};
    font-size: 11px;
    font-weight: 700;
}}
QWidget#ClipRow QPushButton {{
    padding: 4px 8px;
    font-size: 12px;
}}
QPushButton#ExportCard:hover {{
    background-color: #3a3e45;
    border-color: #4d525c;
    color: #f2f3f5;
}}
QPushButton#ExportCard:pressed {{
    background-color: #26292e;
    padding-top: 6px;
    padding-bottom: 4px;
}}
QMenu {{
    background-color: #2e3136;
    color: #f2f3f5;
    border: 1px solid #4d525c;
    border-radius: 5px;
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 14px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background-color: #3a3e45;
    color: #f2f3f5;
}}
QMenu::separator {{
    height: 1px;
    background: #191b1e;
    margin: 4px 6px;
}}
QPushButton#PresetBtn {{
    background-color: #3a3e45;
    border: 1px solid #191b1e;
    border-top: 1px solid #4e535c;
    border-bottom: 2px solid #181a1d;
    padding: 6px 10px;
    font-weight: 500;
    color: #b4b9c2;
}}
QPushButton#PresetBtn:checked {{
    background-color: #121a15;
    border: 1px solid #2a4735;
    color: #65d692;
    font-weight: 700;
}}
QPushButton#ChangeChannelsBtn {{
    background-color: #3a3e45;
    border: 1px solid #4d525c;
    border-bottom: 2px solid #181a1d;
    color: #f2f3f5;
    padding: 6px 12px;
    font-weight: 700;
}}
QPushButton#ChangeChannelsBtn:hover {{
    background-color: #454a52;
    border-color: #ff6229;
}}
QPushButton#ChangeChannelsBtn:pressed {{
    background-color: #2e3136;
}}
QPushButton#BufPresetBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 4px 10px;
    font-family: {_MONO_FONT};
    font-size: 12px;
    font-weight: 600;
    color: #848a94;
}}
QPushButton#BufPresetBtn:hover {{
    background-color: #25272b;
    color: #f2f3f5;
}}
QPushButton#BufPresetBtn:checked {{
    background-color: #121a15;
    border: 1px solid #2a4735;
    color: #65d692;
}}
QPushButton#BufPresetBtn:focus {{
    border: 2px solid #ff8659;
}}
QFrame#DropZone {{
    background-color: #202226;
    border: 1px dashed #4d525c;
    border-radius: 8px;
}}
QFrame#DropZone:hover {{
    background-color: #26292e;
    border-color: #848a94;
}}
QFrame#DropZone[dragOver="true"] {{
    background-color: #2b2320;
    border: 1px dashed #ff6229;
}}
QLineEdit, QComboBox, QSpinBox {{
    background-color: #141618;
    border: 1px solid #191b1e;
    border-radius: 5px;
    padding: 6px 10px;
    color: #f2f3f5;
}}
QSpinBox {{
    padding: 3px 6px;
    font-family: {_MONO_FONT};
    font-size: 12px;
    font-weight: 600;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{
    border: 2px solid #ff8659;
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
    background: transparent;
}}
QComboBox QAbstractItemView {{
    background-color: #202226;
    color: #f2f3f5;
    border: 1px solid #4d525c;
    selection-background-color: #3a3e45;
    selection-color: #f2f3f5;
    outline: 0;
    padding: 4px;
}}
QSlider::groove:horizontal {{
    height: 6px;
    background: #141618;
    border: 1px solid #191b1e;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: #4d525c;
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: #ff6229;
    border: 1px solid #000000;
    width: 12px;
    height: 16px;
    margin: -6px 0;
    border-radius: 2px;
}}
QSlider::handle:horizontal:hover {{
    background: #ff7542;
}}
QSlider::handle:horizontal:disabled {{
    background: #4d525c;
    border: 1px solid #191b1e;
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: #202226;
    width: 8px;
    border-radius: 4px;
    margin: 2px 0;
}}
QScrollBar::handle:vertical {{
    background: #3a3e45;
    border-radius: 4px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: #4d525c;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QPlainTextEdit {{
    background-color: #141618;
    border: 1px solid #191b1e;
    border-radius: 5px;
    padding: 8px;
    color: #d8dce3;
    font-family: {_UI_FONT};
    font-size: 12px;
}}
QProgressBar {{
    background-color: #141618;
    border: 1px solid #191b1e;
    border-radius: 4px;
    text-align: center;
    color: #f2f3f5;
    font-family: {_MONO_FONT};
    font-size: 11px;
    font-weight: 600;
    min-height: 16px;
}}
QProgressBar::chunk {{
    background-color: #ff6229;
    border-radius: 3px;
}}
QToolTip {{
    background-color: #141618;
    color: #f2f3f5;
    border: 1px solid #4d525c;
    border-radius: 5px;
    padding: 6px 10px;
    font-size: 12px;
}}
"""


class _ClipMicStyle(QProxyStyle):
    """Draw hardware checkboxes with OLED green fill and enforce pointer cursors on interactive widgets."""

    def polish(self, arg) -> None:
        super().polish(arg)
        if isinstance(arg, (QPushButton, QCheckBox, QComboBox, QSlider)):
            arg.setCursor(Qt.CursorShape.PointingHandCursor)

    def pixelMetric(self, metric, option=None, widget=None) -> int:
        if metric in (
            QStyle.PixelMetric.PM_IndicatorWidth,
            QStyle.PixelMetric.PM_IndicatorHeight,
        ):
            return 16
        return super().pixelMetric(metric, option, widget)

    def drawPrimitive(self, element, option, painter, widget=None) -> None:
        if element == QStyle.PrimitiveElement.PE_IndicatorCheckBox:
            rect = QRectF(option.rect).adjusted(1.0, 1.0, -1.0, -1.0)
            enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
            checked = bool(option.state & QStyle.StateFlag.State_On)
            hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
            focused = bool(option.state & QStyle.StateFlag.State_HasFocus)

            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not enabled:
                fill = QColor("#141618")
                border = QColor("#2a2d32")
            elif checked:
                fill = QColor("#121a15")
                border = QColor("#ff8659" if focused else ("#65d692" if hovered else "#2a4735"))
            else:
                fill = QColor("#1c1f23" if hovered else "#141618")
                border = QColor("#ff8659" if focused else ("#848a94" if hovered else "#4d525c"))

            painter.setBrush(fill)
            painter.setPen(QPen(border, 1.5 if (checked or focused) else 1.1))
            painter.drawRoundedRect(rect, 3.0, 3.0)

            if checked:
                ck_pen = QPen(QColor("#65d692" if enabled else "#848a94"), 1.9)
                ck_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                ck_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(ck_pen)
                x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
                painter.drawLine(
                    QPointF(x + w * 0.24, y + h * 0.52),
                    QPointF(x + w * 0.44, y + h * 0.72),
                )
                painter.drawLine(
                    QPointF(x + w * 0.44, y + h * 0.72),
                    QPointF(x + w * 0.78, y + h * 0.30),
                )
            painter.restore()
            return
        super().drawPrimitive(element, option, painter, widget)


def _install_app_style() -> None:
    app = QApplication.instance()
    if app is not None and not isinstance(app.style(), _ClipMicStyle):
        app.setStyle(_ClipMicStyle(app.style()))


def _trim_working_set() -> None:
    """Ask Windows to trim unused working-set pages while hidden in the system tray."""
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wt.HANDLE
        hproc = kernel32.GetCurrentProcess()
        empty_ws = getattr(kernel32, "K32EmptyWorkingSet", None)
        if empty_ws is None:
            empty_ws = ctypes.windll.psapi.EmptyWorkingSet
        empty_ws.argtypes = [wt.HANDLE]
        empty_ws.restype = wt.BOOL
        empty_ws(hproc)
    except Exception:
        pass


def apply_dark_titlebar(widget: QWidget, bg_hex: str = "#1a1c1f") -> None:
    """Apply Windows 10/11 dark native title bar matching ClipMic's background."""
    if sys.platform != "win32":
        return
    try:
        hwnd = ctypes.c_void_p(int(widget.winId()))
        if not hwnd.value:
            return
        dwmapi = ctypes.windll.dwmapi
        dark = ctypes.c_int(1)
        # DWMWA_USE_IMMERSIVE_DARK_MODE: 20 (Win10 20H1+ / Win11), fallback 19 (older Win10)
        hr = dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))
        if hr != 0:
            dwmapi.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(dark), ctypes.sizeof(dark))

        hx = bg_hex.lstrip("#")
        if len(hx) == 6:
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            caption_color = ctypes.c_uint32((b << 16) | (g << 8) | r)
            # DWMWA_CAPTION_COLOR = 35 (Windows 11)
            dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption_color), ctypes.sizeof(caption_color))

        # DWMWA_TEXT_COLOR = 36 (#EAEAEF -> 0x00EFEAEA)
        text_color = ctypes.c_uint32(0x00EFEAEA)
        dwmapi.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text_color), ctypes.sizeof(text_color))
    except Exception:
        pass


def bring_window_to_front_once(widget: QWidget) -> None:
    """Pop a window above the active app (e.g. borderless game) without pinning it on top."""
    widget.show()
    widget.raise_()
    widget.activateWindow()
    if sys.platform != "win32":
        return
    try:
        hwnd = wt.HWND(int(widget.winId()))
        if not hwnd.value:
            return
        user32 = ctypes.windll.user32
        user32.SetWindowPos.argtypes = [
            wt.HWND,
            wt.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        user32.SetWindowPos.restype = wt.BOOL
        flags = 0x0001 | 0x0002 | 0x0040  # SWP_NOSIZE | SWP_NOMOVE | SWP_SHOWWINDOW
        # Bounce HWND_TOPMOST (-1) -> HWND_NOTOPMOST (-2) so the dialog pops over
        # borderless-fullscreen games on open, yet yields cleanly when clicking back.
        user32.SetWindowPos(hwnd, wt.HWND(-1), 0, 0, 0, 0, flags)
        user32.SetWindowPos(hwnd, wt.HWND(-2), 0, 0, 0, 0, flags)
    except Exception:
        pass


def _text_align() -> Qt.AlignmentFlag:
    """Force explicit absolute horizontal alignment so Latin text aligns flush-right in Arabic RTL."""
    if is_rtl():
        return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignAbsolute | Qt.AlignmentFlag.AlignVCenter
    return Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignAbsolute | Qt.AlignmentFlag.AlignVCenter


def ensure_on_screen(widget: QWidget) -> None:
    """Clamp widget size and position to an available monitor so it never spawns off-screen."""
    app = QApplication.instance()
    if app is None:
        return
    screen = widget.screen()
    if screen is None:
        screen = app.screenAt(widget.frameGeometry().center())
    if screen is None:
        screen = app.primaryScreen()
    if screen is None:
        return
    avail = screen.availableGeometry()
    max_w = max(420, int(avail.width() * 0.94))
    max_h = max(320, int(avail.height() * 0.92))
    w = min(widget.width(), max_w)
    h = min(widget.height(), max_h)
    if w != widget.width() or h != widget.height():
        widget.resize(w, h)
    geo = widget.frameGeometry()
    if not avail.intersects(geo) or geo.top() < avail.top() or geo.left() < avail.left():
        nx = avail.left() + max(0, (avail.width() - w) // 2)
        ny = avail.top() + max(0, (avail.height() - h) // 2)
        widget.move(nx, ny)
    else:
        nx = min(max(geo.left(), avail.left()), max(avail.left(), avail.right() - w + 1))
        ny = min(max(geo.top(), avail.top()), max(avail.top(), avail.bottom() - h + 1))
        if nx != geo.left() or ny != geo.top():
            widget.move(nx, ny)


def make_app_icon() -> QIcon:
    ico = paths.bundled_asset("clipmic.ico")
    if ico.is_file():
        icon = QIcon(str(ico))
        if not icon.isNull():
            return icon
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor("#2563EB"))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(4, 4, 56, 56, 14, 14)
    p.setBrush(QColor("#38BDF8"))
    for idx, h in enumerate((16, 30, 38, 24, 14)):
        x = 14 + idx * 8
        y = (64 - h) // 2
        p.drawRoundedRect(x, y, 5, h, 2, 2)
    p.end()
    return QIcon(pm)


def make_app_logo_pixmap(height: int = 18, dpr: float = 2.0) -> QPixmap:
    """Render the bundled app icon tightly cropped to its opaque bounds for crisp header display."""
    img = make_app_icon().pixmap(QSize(256, 256)).toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    min_x, min_y, max_x, max_y = w, h, -1, -1
    for y in range(h):
        for x in range(w):
            if img.pixelColor(x, y).alpha() > 8:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x >= min_x and max_y >= min_y:
        img = img.copy(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
    target_h = max(1, int(round(height * dpr)))
    scaled = img.scaledToHeight(target_h, Qt.TransformationMode.SmoothTransformation)
    pm = QPixmap.fromImage(scaled)
    pm.setDevicePixelRatio(dpr)
    return pm


class HotkeyCaptureButton(QPushButton):
    """Click and press a key combo to assign a global hotkey."""

    hotkey_changed = Signal(str)

    def __init__(self, initial: str = "", allow_empty: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("KeycapBtn")
        self._hotkey = initial.strip()
        self._allow_empty = allow_empty
        self._capturing = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.clicked.connect(self._start_capture)
        self._refresh_text()

    def hotkey(self) -> str:
        return self._hotkey

    def set_hotkey(self, hk: str) -> None:
        self._hotkey = hk.strip()
        self._capturing = False
        self._refresh_text()

    def _refresh_text(self) -> None:
        if self._capturing:
            self.setText(t("hotkey.press"))
        elif self._hotkey:
            self.setText(ltr(self._hotkey))
        else:
            self.setText(t("hotkey.set"))

    def retranslate_ui(self) -> None:
        self._refresh_text()

    def _start_capture(self) -> None:
        self._capturing = True
        self._refresh_text()
        self.setFocus()

    def focusOutEvent(self, event) -> None:
        if self._capturing:
            self._capturing = False
            self._refresh_text()
        super().focusOutEvent(event)

    def keyPressEvent(self, event) -> None:
        if not self._capturing:
            super().keyPressEvent(event)
            return

        key = event.key()
        if key in (
            Qt.Key.Key_Control,
            Qt.Key.Key_Shift,
            Qt.Key.Key_Alt,
            Qt.Key.Key_Meta,
        ):
            return

        if key == Qt.Key.Key_Escape:
            self._capturing = False
            self._refresh_text()
            return

        if key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete) and self._allow_empty:
            self._hotkey = ""
            self._capturing = False
            self._refresh_text()
            self.hotkey_changed.emit("")
            return

        mods = event.modifiers()
        parts: list[str] = []
        if mods & Qt.KeyboardModifier.ControlModifier:
            parts.append("Ctrl")
        if mods & Qt.KeyboardModifier.AltModifier:
            parts.append("Alt")
        if mods & Qt.KeyboardModifier.ShiftModifier:
            parts.append("Shift")

        key_name = QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText)
        if not key_name:
            return
        shifted_map = {
            "!": "1", "@": "2", "#": "3", "$": "4", "%": "5",
            "^": "6", "&": "7", "*": "8", "(": "9", ")": "0",
            "_": "-", "+": "=",
        }
        key_name = shifted_map.get(key_name, key_name).upper()
        if (mods & Qt.KeyboardModifier.KeypadModifier) and len(key_name) == 1 and "0" <= key_name <= "9":
            key_name = f"NUMPAD{key_name}"
        parts.append(key_name)
        candidate = "+".join(parts)

        if parse_hotkey(candidate) is None:
            return

        self._hotkey = candidate
        self._capturing = False
        self._refresh_text()
        self.hotkey_changed.emit(candidate)


class WaveformWidget(QWidget):
    """Interactive HiDPI audio waveform with cached peak pixmaps, trim handles, and draggable playhead."""

    range_changed = Signal(float, float)
    playhead_scrubbed = Signal(float)
    playhead_scrub_finished = Signal(float)

    _BG_COLOR = QColor("#141618")
    _BORDER_PEN = QPen(QColor("#191b1e"), 1)
    _BASE_PEN = QPen(QColor("#25272b"), 1)
    _BAR_DIM = QColor("#3a3e45")
    _BAR_LIT = QColor("#f2f3f5")
    _SEL_FILL = QColor(101, 214, 146, 20)
    _START_COLOR = QColor("#65d692")
    _END_COLOR = QColor("#ff6229")
    _START_PEN = QPen(_START_COLOR, 2)
    _END_PEN = QPen(_END_COLOR, 2)
    _PLAYHEAD_COLOR = QColor("#ff8659")
    _PLAYHEAD_PEN = QPen(_PLAYHEAD_COLOR, 2)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.setMinimumHeight(120)
        self.setMouseTracking(True)
        self._peaks = np.zeros(220, dtype=np.float32)
        self._duration = 0.0
        self._start_s = 0.0
        self._end_s = 0.0
        self._playhead_s: Optional[float] = None
        self._dragging: Optional[str] = None
        self._pad_x = 14
        self._cache_dim: Optional[QPixmap] = None
        self._cache_lit: Optional[QPixmap] = None
        self._cache_key: Optional[tuple[int, int, int]] = None

    def set_playhead(self, sec: Optional[float]) -> None:
        self._playhead_s = sec
        self.update()

    def playhead(self) -> Optional[float]:
        return self._playhead_s

    def is_scrubbing(self) -> bool:
        return self._dragging == "playhead"

    def _invalidate_cache(self) -> None:
        self._cache_dim = None
        self._cache_lit = None
        self._cache_key = None

    def release_cache(self) -> None:
        self._invalidate_cache()

    def set_audio(self, peaks: np.ndarray, duration_s: float) -> None:
        self._peaks = np.asarray(peaks, dtype=np.float32)
        self._duration = max(0.01, float(duration_s))
        self._start_s = 0.0
        self._end_s = self._duration
        self._invalidate_cache()
        self.update()
        self.range_changed.emit(self._start_s, self._end_s)

    def _ensure_peak_cache(self) -> None:
        w, h = max(1, self.width()), max(1, self.height())
        dpr = max(1.0, float(self.devicePixelRatioF()))
        key = (w, h, int(round(dpr * 100)))
        if self._cache_key == key and self._cache_dim is not None and self._cache_lit is not None:
            return

        pw = max(1, int(round(w * dpr)))
        ph = max(1, int(round(h * dpr)))

        dim_pm = QPixmap(pw, ph)
        dim_pm.setDevicePixelRatio(dpr)
        dim_pm.fill(Qt.GlobalColor.transparent)

        lit_pm = QPixmap(pw, ph)
        lit_pm.setDevicePixelRatio(dpr)
        lit_pm.fill(Qt.GlobalColor.transparent)

        usable_w = max(1, w - 2 * self._pad_x)
        mid_y = h / 2.0

        p_dim = QPainter(dim_pm)
        p_dim.setRenderHint(QPainter.RenderHint.Antialiasing)
        p_dim.setBrush(self._BG_COLOR)
        p_dim.setPen(self._BORDER_PEN)
        p_dim.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 8.0, 8.0)
        p_dim.setPen(self._BASE_PEN)
        p_dim.drawLine(self._pad_x, int(round(mid_y)), w - self._pad_x, int(round(mid_y)))

        p_lit = QPainter(lit_pm)
        p_lit.setRenderHint(QPainter.RenderHint.Antialiasing)

        n = len(self._peaks)
        if n > 0:
            step = usable_w / n
            bar_w = max(1.5, step * 0.65)
            max_amp = max(4.0, (h - 24) / 2.0)
            p_dim.setBrush(self._BAR_DIM)
            p_dim.setPen(Qt.PenStyle.NoPen)
            p_lit.setBrush(self._BAR_LIT)
            p_lit.setPen(Qt.PenStyle.NoPen)
            for i in range(n):
                bx = self._pad_x + i * step
                bh = max(2.0, float(self._peaks[i]) * max_amp * 2.0)
                rect = QRectF(bx, mid_y - bh / 2.0, bar_w, bh)
                p_dim.drawRoundedRect(rect, 1.0, 1.0)
                p_lit.drawRoundedRect(rect, 1.0, 1.0)

        p_dim.end()
        p_lit.end()

        self._cache_dim = dim_pm
        self._cache_lit = lit_pm
        self._cache_key = key

    def set_range(self, start_s: float, end_s: float) -> None:
        self._start_s = max(0.0, min(start_s, self._duration - 0.1))
        self._end_s = max(self._start_s + 0.1, min(end_s, self._duration))
        if self._playhead_s is not None:
            self._playhead_s = max(self._start_s, min(self._end_s, self._playhead_s))
        self.update()
        self.range_changed.emit(self._start_s, self._end_s)

    def trim_range(self) -> tuple[float, float]:
        return self._start_s, self._end_s

    def _s_to_x(self, sec: float) -> float:
        usable_w = max(1, self.width() - 2 * self._pad_x)
        return self._pad_x + (sec / self._duration) * usable_w

    def _x_to_s(self, x: float) -> float:
        usable_w = max(1, self.width() - 2 * self._pad_x)
        frac = (x - self._pad_x) / usable_w
        return max(0.0, min(self._duration, frac * self._duration))

    def _scrub_to_x(self, x: float) -> None:
        sec = max(self._start_s, min(self._end_s, self._x_to_s(x)))
        self._playhead_s = sec
        self.update()
        self.playhead_scrubbed.emit(sec)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x = event.position().x()
        sx = self._s_to_x(self._start_s)
        ex = self._s_to_x(self._end_s)
        # Start/End trim handle hit-testing always takes highest priority
        if abs(x - sx) <= 12 and abs(x - sx) <= abs(x - ex):
            self._dragging = "start"
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif abs(x - ex) <= 12:
            self._dragging = "end"
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self._dragging = "playhead"
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self._scrub_to_x(x)

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        if self._dragging in ("start", "end"):
            self._move_handle(x)
            return
        if self._dragging == "playhead":
            self._scrub_to_x(x)
            return
        sx = self._s_to_x(self._start_s)
        ex = self._s_to_x(self._end_s)
        if abs(x - sx) <= 12 or abs(x - ex) <= 12:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif self._playhead_s is not None and abs(x - self._s_to_x(self._playhead_s)) <= 8:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        was = self._dragging
        self._dragging = None
        if was == "playhead":
            sec = self._playhead_s if self._playhead_s is not None else self._start_s
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.playhead_scrub_finished.emit(sec)

    def _move_handle(self, x: float) -> None:
        sec = self._x_to_s(x)
        min_gap = min(0.15, self._duration * 0.1)
        if self._dragging == "start":
            self._start_s = max(0.0, min(sec, self._end_s - min_gap))
        elif self._dragging == "end":
            self._end_s = min(self._duration, max(sec, self._start_s + min_gap))
        if self._playhead_s is not None:
            self._playhead_s = max(self._start_s, min(self._end_s, self._playhead_s))
        self.update()
        self.range_changed.emit(self._start_s, self._end_s)

    def paintEvent(self, event) -> None:
        self._ensure_peak_cache()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        h = self.height()

        if self._cache_dim is not None:
            p.drawPixmap(0, 0, self._cache_dim)

        sx = self._s_to_x(self._start_s)
        ex = self._s_to_x(self._end_s)
        sel_w = max(1.0, ex - sx)

        # Highlighted selection region + clipped lit waveform bars (zero per-bar redraw on drag)
        p.fillRect(QRectF(sx, 2, sel_w, h - 4), self._SEL_FILL)
        if self._cache_lit is not None:
            p.save()
            p.setClipRect(QRectF(sx, 0, sel_w, h))
            p.drawPixmap(0, 0, self._cache_lit)
            p.restore()

        # Start & End handles (matte muted sage & muted sand)
        for hx, pen, col in (
            (sx, self._START_PEN, self._START_COLOR),
            (ex, self._END_PEN, self._END_COLOR),
        ):
            p.setPen(pen)
            p.drawLine(int(round(hx)), 4, int(round(hx)), h - 4)
            p.setBrush(col)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(hx - 5, 4, 10, 16), 3, 3)

        # Moving playhead line
        if self._playhead_s is not None:
            px = self._s_to_x(max(0.0, min(self._duration, self._playhead_s)))
            p.setPen(self._PLAYHEAD_PEN)
            p.drawLine(int(round(px)), 3, int(round(px)), h - 3)
            p.setBrush(self._PLAYHEAD_COLOR)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(px - 3.5, h - 10, 7, 7))


class _RenderWorker(QObject):
    finished = Signal(str, str)  # wav_path, error

    def __init__(
        self,
        src: Path,
        dst: Path,
        preset: str,
        start_s: float,
        end_s: Optional[float],
        *,
        params: Optional[dict] = None,
        custom_filter: Optional[str] = None,
        effects_list: Optional[list[dict]] = None,
    ) -> None:
        super().__init__()
        self.src = src
        self.dst = dst
        self.preset = preset
        self.start_s = start_s
        self.end_s = end_s
        self.params = params
        self.custom_filter = custom_filter
        self.effects_list = effects_list

    def run(self) -> None:
        try:
            process_clip(
                self.src,
                self.dst,
                preset=self.preset,
                start_s=self.start_s,
                end_s=self.end_s,
                params=self.params,
                custom_filter=self.custom_filter,
                effects_list=self.effects_list,
            )
            self.finished.emit(str(self.dst), "")
        except Exception as exc:
            self.finished.emit("", str(exc))


class _FastClipWorker(QObject):
    """Background worker that persists a Fast Clip source bundle and renders its output WAV."""

    finished = Signal(object, str)  # ClipEntry | None, error

    def __init__(
        self,
        *,
        sliced_snap: Optional[CaptureSnapshot],
        selected_keys: list[str],
        fallback_audio: Optional[np.ndarray],
        fallback_sr: int,
        channel_label: str,
        effect_id: str,
        clip_id: str,
        created_ts: str,
    ) -> None:
        super().__init__()
        self.sliced_snap = sliced_snap
        self.selected_keys = list(selected_keys)
        self.fallback_audio = fallback_audio
        self.fallback_sr = int(fallback_sr)
        self.channel_label = channel_label
        self.effect_id = effect_id
        self.clip_id = clip_id
        self.created_ts = created_ts

    def run(self) -> None:
        tmp_wav: Optional[Path] = None
        try:
            effects_list = load_effects()
            fx = next((item for item in effects_list if item.get("id") == self.effect_id), None)
            if fx is None:
                fx = next((item for item in effects_list if item.get("id") == "normal"), None)
            resolved_fx_id = str(fx["id"]) if fx else "normal"
            fx_display_name = str(fx["name"]) if fx else "Normal"

            src_dir = paths.clip_sources_dir() / self.clip_id
            if self.sliced_snap is not None:
                save_snapshot_bundle(self.sliced_snap, src_dir, self.selected_keys)
                audio_i16, sr = self.sliced_snap.mix(self.selected_keys)
                self.sliced_snap.release()
                self.sliced_snap = None
            else:
                if self.fallback_audio is None or self.fallback_audio.size == 0:
                    self.finished.emit(None, "Empty audio")
                    return
                src_dir.mkdir(parents=True, exist_ok=True)
                write_wav(src_dir / "original.wav", self.fallback_audio, self.fallback_sr)
                audio_i16 = self.fallback_audio
                sr = self.fallback_sr

            if audio_i16.size == 0 or sr <= 0:
                self.finished.emit(None, "Empty audio")
                return

            raw_duration_s = float(len(audio_i16)) / float(sr)
            safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", self.channel_label).strip("_") or "clip"
            dest = paths.clips_dir() / f"fast_{safe_slug[:24]}_{self.clip_id}.wav"
            dest.parent.mkdir(parents=True, exist_ok=True)

            if resolved_fx_id == "normal":
                write_wav(dest, audio_i16, sr)
            else:
                tmp_wav = paths.temp_dir() / f"fast_tmp_{self.clip_id}.wav"
                write_wav(tmp_wav, audio_i16, sr)
                process_clip(
                    tmp_wav,
                    dest,
                    preset=resolved_fx_id,
                    start_s=0.0,
                    end_s=None,
                    effects_list=effects_list,
                )

            out_duration_s = probe_wav_duration(dest) if resolved_fx_id != "normal" else raw_duration_s
            entry = ClipEntry(
                id=self.clip_id,
                name=f"Fast {self.channel_label} {self.created_ts}",
                file=str(dest.relative_to(paths.user_data_dir())),
                hotkey="",
                preset=fx_display_name,
                duration=round(out_duration_s, 2),
                source_dir=f"clips/_sources/{self.clip_id}",
                selected_keys=list(self.selected_keys),
                trim_start=0.0,
                trim_end=round(raw_duration_s, 3),
                effect_id=resolved_fx_id,
            )
            self.finished.emit(entry, "")
        except Exception as exc:
            self.finished.emit(None, str(exc))
        finally:
            if self.sliced_snap is not None:
                try:
                    self.sliced_snap.release()
                except Exception:
                    pass
                self.sliced_snap = None
            if tmp_wav is not None and tmp_wav.is_file():
                try:
                    tmp_wav.unlink()
                except OSError:
                    pass


def _describe_effect(effect: dict) -> str:
    """Short localized summary of an effect's settings for the Manage Effects list."""
    if effect.get("id") == "normal":
        return t("fx.desc_unmodified")
    custom = str(effect.get("custom_filter", "") or "").strip()
    if custom:
        chain = f"{custom[:46]}{'…' if len(custom) > 46 else ''}"
        return t("fx.desc_custom_ffmpeg", chain=ltr(chain))
    p = normalize_params(effect.get("params"))
    parts: list[str] = []
    if abs(p["pitch"] - 1.0) >= 0.01:
        parts.append(t("fx.desc_pitch", val=p["pitch"]))
    if abs(p["speed"] - 1.0) >= 0.01:
        parts.append(t("fx.desc_speed", val=p["speed"]))
    if p["wobble"] > 0:
        parts.append(t("fx.desc_wobble", val=p["wobble"]))
    if p["tone"] != "normal":
        tone_keys = {
            "feminine": "builder.tone_feminine",
            "nasal": "builder.tone_nasal",
            "bad_mic": "builder.tone_bad_mic",
            "underwater": "builder.tone_underwater",
        }
        tk = tone_keys.get(p["tone"])
        parts.append(t(tk) if tk else str(p["tone"]))
    if p["crunch"] > 0:
        parts.append(t("fx.desc_crunch", val=p["crunch"]))
    if p["echo"] != "none":
        echo_keys = {"room": "builder.echo_room", "cathedral": "builder.echo_cathedral"}
        ek = echo_keys.get(p["echo"])
        parts.append(t("fx.desc_echo", echo=t(ek) if ek else str(p["echo"]).title()))
    if p["robot"]:
        parts.append(t("fx.desc_robot"))
    if p["reverse"]:
        parts.append(t("fx.desc_reverse"))
    return " • ".join(parts) if parts else t("fx.desc_neutral")


class BgMuteBridge(QObject):
    """Qt signal bridge around BackgroundAudioController so all open windows stay in sync."""

    state_changed = Signal(bool, int)

    def __init__(
        self,
        controller: BackgroundAudioController,
        *,
        on_percent_changed: Optional[Callable[[int], None]] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._on_percent_changed = on_percent_changed
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(1500)
        self._refresh_timer.timeout.connect(self._on_refresh_tick)

    @property
    def active(self) -> bool:
        return self._controller.active

    @property
    def level_percent(self) -> int:
        return self._controller.level_percent

    def toggle(self) -> bool:
        active = self._controller.toggle()
        self._sync_timer()
        self.state_changed.emit(active, self._controller.level_percent)
        return active

    def set_level_percent(self, pct: int) -> int:
        clamped = self._controller.set_level_percent(pct)
        if self._on_percent_changed is not None:
            try:
                self._on_percent_changed(clamped)
            except Exception:
                pass
        self.state_changed.emit(self._controller.active, clamped)
        return clamped

    def restore(self) -> None:
        was_active = self._controller.active
        self._refresh_timer.stop()
        self._controller.restore()
        if was_active:
            self.state_changed.emit(False, self._controller.level_percent)

    def _sync_timer(self) -> None:
        if self._controller.active:
            if not self._refresh_timer.isActive():
                self._refresh_timer.start()
        else:
            self._refresh_timer.stop()

    def _on_refresh_tick(self) -> None:
        if not self._controller.active:
            self._refresh_timer.stop()
            return
        self._controller.refresh()


class BgMuteControl(QWidget):
    """Compact synced toggle + level-percentage picker for muting/ducking background apps."""

    _PRESETS: tuple[int, ...] = (0, 5, 10, 15, 25)

    def __init__(self, bridge: BgMuteBridge, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._bridge = bridge

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        self._toggle_btn = QPushButton()
        self._toggle_btn.setFixedWidth(34)
        self._toggle_btn.setIconSize(QSize(15, 15))
        self._toggle_btn.clicked.connect(self._on_toggle)

        self._level_btn = QPushButton()
        self._level_btn.setFixedWidth(48)
        self._level_btn.setStyleSheet(
            f"font-family: {_MONO_FONT}; font-size: 11px; font-weight: 700; padding: 5px 4px;"
        )
        self._level_btn.clicked.connect(self._open_level_menu)

        lay.addWidget(self._toggle_btn)
        lay.addWidget(self._level_btn)

        self._bridge.state_changed.connect(self._sync_ui)
        self._sync_ui(self._bridge.active, self._bridge.level_percent)

    def _on_toggle(self) -> None:
        self._bridge.toggle()

    def _open_level_menu(self) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(DARK_QSS)
        cur_pct = self._bridge.level_percent

        for pct in self._PRESETS:
            label = t("bg_mute.preset_full_mute") if pct == 0 else t("bg_mute.preset_duck", pct=pct)
            act = menu.addAction(label)
            act.setCheckable(True)
            act.setChecked(cur_pct == pct)
            act.triggered.connect(lambda _checked=False, p=pct: self._bridge.set_level_percent(p))

        menu.addSeparator()

        custom_row = QWidget(menu)
        row_lay = QHBoxLayout(custom_row)
        row_lay.setContentsMargins(10, 6, 10, 6)
        row_lay.setSpacing(6)
        lbl = QLabel(t("bg_mute.custom_label"))
        lbl.setStyleSheet("color: #b4b9c2; font-size: 11px; font-weight: 600;")
        spin = QSpinBox(custom_row)
        spin.setRange(0, 99)
        spin.setSuffix("%")
        spin.setValue(cur_pct)
        spin.setFixedWidth(68)
        spin.valueChanged.connect(self._bridge.set_level_percent)
        row_lay.addWidget(lbl)
        row_lay.addWidget(spin)

        custom_act = QWidgetAction(menu)
        custom_act.setDefaultWidget(custom_row)
        menu.addAction(custom_act)

        pos = self._level_btn.mapToGlobal(self._level_btn.rect().bottomLeft())
        menu.exec(pos)

    def _sync_ui(self, active: bool, pct: int) -> None:
        self._toggle_btn.setText("")
        if active:
            self._toggle_btn.setObjectName("Danger")
            self._toggle_btn.setIcon(_svg_icon("speaker_mute", "#f28c8c", 15))
            self._toggle_btn.setToolTip(t("bg_mute.tooltip_active"))
        else:
            self._toggle_btn.setObjectName("")
            self._toggle_btn.setIcon(_svg_icon("speaker_mute", "#b4b9c2", 15))
            self._toggle_btn.setToolTip(t("bg_mute.tooltip_off"))
        self._toggle_btn.style().unpolish(self._toggle_btn)
        self._toggle_btn.style().polish(self._toggle_btn)
        self._level_btn.setText(ltr(f"{pct}%"))
        self._level_btn.setToolTip(t("bg_mute.level_tooltip"))

    def retranslate_ui(self) -> None:
        self._sync_ui(self._bridge.active, self._bridge.level_percent)


class EffectBuilderDialog(QDialog):
    """Visual slider/toggle Effect Builder with live clip preview."""

    playback_done = Signal(int)

    _TONE_ITEMS = (
        ("builder.tone_normal", "normal"),
        ("builder.tone_feminine", "feminine"),
        ("builder.tone_nasal", "nasal"),
        ("builder.tone_bad_mic", "bad_mic"),
        ("builder.tone_underwater", "underwater"),
    )
    _ECHO_ITEMS = (
        ("builder.echo_none", "none"),
        ("builder.echo_room", "room"),
        ("builder.echo_cathedral", "cathedral"),
    )

    def __init__(
        self,
        injector: MicInjector,
        get_volumes: Callable[[], tuple[bool, float, float]],
        *,
        preview_wav: Optional[Path] = None,
        preview_range: tuple[float, Optional[float]] = (0.0, None),
        effect: Optional[dict] = None,
        duplicate: bool = False,
        bg_mute_bridge: Optional[BgMuteBridge] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._injector = injector
        self._get_volumes = get_volumes
        self._bg_mute_bridge = bg_mute_bridge
        self._preview_wav = preview_wav if (preview_wav and preview_wav.is_file()) else None
        self._preview_range = preview_range
        self._editing_id: Optional[str] = None
        self._editing_builtin = False
        self.saved_effect: Optional[dict] = None

        self._tmp_dir = paths.temp_dir()
        self._created_temps: list[Path] = []
        self._sample_wav: Optional[Path] = None
        self._worker_thread: Optional[QThread] = None
        self._worker: Optional[_RenderWorker] = None

        if effect and not duplicate:
            self._editing_id = str(effect.get("id", "") or "") or None
            self._editing_builtin = bool(effect.get("builtin", False))
            title_txt = t("builder.title_edit")
            init_name = str(effect.get("name", ""))
            disp_name = localize_effect_name(self._editing_id, init_name)
            hdr_txt = f"{title_txt} — {disp_name}" if disp_name and disp_name != init_name else title_txt
        elif effect and duplicate:
            title_txt = t("builder.title_duplicate")
            src_disp = localize_effect_name(
                str(effect.get("id", "") or "") or None,
                str(effect.get("name", "Effect")),
            )
            init_name = t("builder.copy_suffix", name=src_disp)
            hdr_txt = title_txt
        else:
            title_txt = t("builder.title_new")
            init_name = ""
            hdr_txt = title_txt

        init_params = normalize_params(effect.get("params") if effect else None)
        init_custom = str(effect.get("custom_filter", "") or "") if effect else ""

        self.setWindowTitle(t("builder.window_title", title=title_txt))
        self.setWindowIcon(make_app_icon())
        self.resize(470, 430)
        self.setMinimumWidth(420)
        self.setStyleSheet(DARK_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QLabel(hdr_txt)
        hdr.setStyleSheet("font-size: 15px; font-weight: 700; color: #F9FAFB;")
        root.addWidget(hdr)

        # Name input
        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        name_row.addWidget(QLabel(t("builder.name_label")))
        self._name_edit = QLineEdit(init_name)
        self._name_edit.setPlaceholderText(t("builder.name_placeholder"))
        name_row.addWidget(self._name_edit, 1)
        root.addLayout(name_row)

        # Sliders & toggles card
        card = QFrame()
        card.setObjectName("Card")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(12, 12, 12, 12)
        c_lay.setSpacing(10)

        def _make_slider_row(
            label: str,
            lo: int,
            hi: int,
            val: int,
            fmt: Callable[[int], str],
            tip: str,
        ) -> tuple[QSlider, QLabel]:
            row = QHBoxLayout()
            row.setSpacing(8)
            lbl = QLabel(label)
            lbl.setMinimumWidth(68)
            lbl.setStyleSheet("color: #D4D4D8;")
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(val)
            sl.setToolTip(tip)
            val_lbl = QLabel(ltr(fmt(val)))
            val_lbl.setMinimumWidth(48)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val_lbl.setStyleSheet("color: #A1A1AA; font-family: Consolas, monospace; font-size: 12px;")
            sl.valueChanged.connect(lambda v, f=fmt, out=val_lbl: out.setText(ltr(f(v))))
            row.addWidget(lbl)
            row.addWidget(sl, 1)
            row.addWidget(val_lbl)
            c_lay.addLayout(row)
            return sl, val_lbl

        self._pitch_sl, _ = _make_slider_row(
            t("builder.pitch_label"),
            60,
            180,
            int(round(init_params["pitch"] * 100)),
            lambda v: f"{v / 100.0:.2f}x",
            t("builder.pitch_tooltip"),
        )
        self._speed_sl, _ = _make_slider_row(
            t("builder.speed_label"),
            55,
            180,
            int(round(init_params["speed"] * 100)),
            lambda v: f"{v / 100.0:.2f}x",
            t("builder.speed_tooltip"),
        )
        self._wobble_sl, _ = _make_slider_row(
            t("builder.wobble_label"),
            0,
            100,
            int(init_params["wobble"]),
            lambda v: f"{v}%",
            t("builder.wobble_tooltip"),
        )
        self._crunch_sl, _ = _make_slider_row(
            t("builder.crunch_label"),
            0,
            100,
            int(init_params["crunch"]),
            lambda v: f"{v}%",
            t("builder.crunch_tooltip"),
        )

        # Tone & Echo dropdowns
        drop_row = QHBoxLayout()
        drop_row.setSpacing(10)

        self._tone_combo = QComboBox()
        self._tone_combo.setToolTip(t("builder.tone_tooltip"))
        for label_key, key in self._TONE_ITEMS:
            self._tone_combo.addItem(t(label_key), key)
        tidx = self._tone_combo.findData(init_params["tone"])
        if tidx >= 0:
            self._tone_combo.setCurrentIndex(tidx)

        self._echo_combo = QComboBox()
        self._echo_combo.setToolTip(t("builder.echo_tooltip"))
        for label_key, key in self._ECHO_ITEMS:
            self._echo_combo.addItem(t(label_key), key)
        eidx = self._echo_combo.findData(init_params["echo"])
        if eidx >= 0:
            self._echo_combo.setCurrentIndex(eidx)

        drop_row.addWidget(QLabel(t("builder.tone_label")))
        drop_row.addWidget(self._tone_combo, 1)
        drop_row.addSpacing(6)
        drop_row.addWidget(QLabel(t("builder.echo_label")))
        drop_row.addWidget(self._echo_combo, 1)
        c_lay.addLayout(drop_row)

        # Toggles
        tog_row = QHBoxLayout()
        tog_row.setSpacing(16)
        self._robot_chk = QCheckBox(t("builder.robot_chk"))
        self._robot_chk.setToolTip(t("builder.robot_tooltip"))
        self._robot_chk.setChecked(bool(init_params["robot"]))
        self._reverse_chk = QCheckBox(t("builder.reverse_chk"))
        self._reverse_chk.setToolTip(t("builder.reverse_tooltip"))
        self._reverse_chk.setChecked(bool(init_params["reverse"]))
        tog_row.addWidget(self._robot_chk)
        tog_row.addWidget(self._reverse_chk)
        tog_row.addStretch()
        c_lay.addLayout(tog_row)

        # Optional advanced FFmpeg filter override (collapsed by default)
        self._adv_chk = QCheckBox(t("builder.adv_chk"))
        self._adv_chk.setToolTip(t("builder.adv_tooltip"))
        self._adv_chk.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        self._custom_edit = QLineEdit(init_custom)
        self._custom_edit.setPlaceholderText(t("builder.adv_placeholder"))
        has_custom = bool(init_custom.strip())
        self._adv_chk.setChecked(has_custom)
        self._custom_edit.setVisible(has_custom)
        self._adv_chk.toggled.connect(self._on_adv_toggled)
        c_lay.addWidget(self._adv_chk)
        c_lay.addWidget(self._custom_edit)

        root.addWidget(card)

        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        root.addWidget(self._status_lbl)

        # Preview & Save bar
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._preview_btn = QPushButton(t("common.preview"))
        self._preview_btn.setToolTip(
            t("builder.preview_clip_tooltip")
            if self._preview_wav
            else t("builder.preview_sample_tooltip")
        )
        self._preview_btn.clicked.connect(self._on_preview)

        self._stop_btn = QPushButton(t("common.stop"))
        self._stop_btn.setToolTip(t("builder.stop_tooltip"))
        self._stop_btn.clicked.connect(self._on_stop)

        self._reset_btn = QPushButton(t("common.reset"))
        self._reset_btn.setToolTip(t("builder.reset_tooltip"))
        self._reset_btn.clicked.connect(self._on_reset)

        cancel_btn = QPushButton(t("common.cancel"))
        cancel_btn.clicked.connect(self.reject)

        self._save_btn = QPushButton(t("builder.save_btn"))
        self._save_btn.setObjectName("Primary")
        self._save_btn.setToolTip(t("builder.save_tooltip"))
        self._save_btn.clicked.connect(self._on_save)

        btn_row.addWidget(self._preview_btn)
        btn_row.addWidget(self._stop_btn)
        if self._bg_mute_bridge is not None:
            self._bg_mute_ctrl = BgMuteControl(self._bg_mute_bridge, self)
            btn_row.addWidget(self._bg_mute_ctrl)
        btn_row.addWidget(self._reset_btn)
        btn_row.addStretch()
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self._save_btn)
        root.addLayout(btn_row)

        self._play_seq = 0
        self._preview_cancelled = False
        self.playback_done.connect(self._on_playback_done)

    def _on_playback_done(self, seq: int) -> None:
        if seq != self._play_seq:
            return
        self._status_lbl.setText("")

    def _on_adv_toggled(self, checked: bool) -> None:
        self._custom_edit.setVisible(bool(checked))
        if not checked:
            self._custom_edit.clear()
        self.adjustSize()
        ensure_on_screen(self)

    def _current_params(self) -> dict:
        return normalize_params(
            {
                "pitch": self._pitch_sl.value() / 100.0,
                "speed": self._speed_sl.value() / 100.0,
                "wobble": self._wobble_sl.value(),
                "echo": self._echo_combo.currentData(),
                "tone": self._tone_combo.currentData(),
                "crunch": self._crunch_sl.value(),
                "robot": self._robot_chk.isChecked(),
                "reverse": self._reverse_chk.isChecked(),
            }
        )

    def _current_custom_filter(self) -> str:
        if not self._adv_chk.isChecked():
            return ""
        return self._custom_edit.text().strip()

    def _on_reset(self) -> None:
        p = DEFAULT_PARAMS
        self._pitch_sl.setValue(int(round(p["pitch"] * 100)))
        self._speed_sl.setValue(int(round(p["speed"] * 100)))
        self._wobble_sl.setValue(int(p["wobble"]))
        self._crunch_sl.setValue(int(p["crunch"]))
        self._tone_combo.setCurrentIndex(0)
        self._echo_combo.setCurrentIndex(0)
        self._robot_chk.setChecked(False)
        self._reverse_chk.setChecked(False)
        self._adv_chk.setChecked(False)
        self._custom_edit.clear()

    def _get_preview_source(self) -> tuple[Path, float, Optional[float]]:
        if self._preview_wav and self._preview_wav.is_file():
            return self._preview_wav, self._preview_range[0], self._preview_range[1]
        if self._sample_wav is None or not self._sample_wav.is_file():
            self._sample_wav = self._tmp_dir / f"fx_sample_{uuid.uuid4().hex[:8]}.wav"
            make_preview_sample_wav(self._sample_wav)
            self._created_temps.append(self._sample_wav)
        return self._sample_wav, 0.0, None

    def _on_preview(self) -> None:
        if self._worker_thread and self._worker_thread.isRunning():
            return
        self._preview_cancelled = False
        self._injector.stop()
        src, start_s, end_s = self._get_preview_source()
        out_wav = self._tmp_dir / f"fx_prev_{uuid.uuid4().hex[:8]}.wav"
        self._created_temps.append(out_wav)
        self._preview_btn.setDisabled(True)
        self._save_btn.setDisabled(True)
        self._status_lbl.setText(t("builder.status_rendering"))

        thread = QThread(self)
        worker = _RenderWorker(
            src,
            out_wav,
            "Custom Preview",
            start_s,
            end_s,
            params=self._current_params(),
            custom_filter=self._current_custom_filter(),
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_preview_rendered, Qt.ConnectionType.QueuedConnection)
        self._worker_thread = thread
        self._worker = worker
        thread.start()

    @Slot(str, str)
    def _on_preview_rendered(self, wav_str: str, err: str) -> None:
        thread = self._worker_thread
        if thread is not None:
            thread.quit()
            thread.wait(2000)
        self._worker_thread = None
        self._worker = None
        self._preview_btn.setDisabled(False)
        self._save_btn.setDisabled(False)
        if self._preview_cancelled:
            self._preview_cancelled = False
            return
        if err:
            self._status_lbl.setText("")
            QMessageBox.warning(self, t("builder.err_preview_title"), err)
            return
        _mon, mon_vol, _mic_vol = self._get_volumes()
        self._play_seq += 1
        seq = self._play_seq
        self._status_lbl.setText(t("builder.status_playing"))
        self._injector.play_wav(
            Path(wav_str),
            volume=mon_vol,
            send_to_mic=False,
            monitor_enabled=True,
            on_done=lambda s=seq: self.playback_done.emit(s),
        )

    def _on_stop(self) -> None:
        self._preview_cancelled = True
        self._play_seq += 1
        self._injector.stop()
        self._status_lbl.setText(t("common.stopped"))

    def _on_save(self) -> None:
        name = self._name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, t("builder.err_name_required_title"), t("builder.err_name_required_body"))
            self._name_edit.setFocus()
            return
        if name.lower() == "normal":
            QMessageBox.warning(self, t("builder.err_reserved_title"), t("builder.err_reserved_body"))
            self._name_edit.setFocus()
            return

        payload = {
            "id": self._editing_id or "",
            "name": name,
            "builtin": self._editing_builtin,
            "params": self._current_params(),
            "custom_filter": self._current_custom_filter(),
        }
        try:
            saved, _all = upsert_effect(payload)
        except Exception as exc:
            QMessageBox.warning(self, t("builder.err_save_title"), str(exc))
            return
        self.saved_effect = saved
        self.accept()

    def _cleanup_temps(self) -> None:
        for p in self._created_temps:
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        self._created_temps.clear()
        self._sample_wav = None

    def _shutdown_worker(self) -> None:
        self._injector.stop()
        if self._worker_thread and self._worker_thread.isRunning():
            self._worker_thread.quit()
            self._worker_thread.wait(1500)
        self._worker_thread = None
        self._worker = None
        self._cleanup_temps()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not getattr(self, "_dark_titlebar_applied", False):
            self._dark_titlebar_applied = True
            apply_dark_titlebar(self)

    def closeEvent(self, event) -> None:
        self._shutdown_worker()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._shutdown_worker()
        super().done(result)


class ManageEffectsDialog(QDialog):
    """Compact manager to create, edit, duplicate, delete, or restore voice effects."""

    effects_changed = Signal()

    def __init__(
        self,
        injector: MicInjector,
        get_volumes: Callable[[], tuple[bool, float, float]],
        *,
        preview_wav: Optional[Path] = None,
        preview_range: tuple[float, Optional[float]] = (0.0, None),
        bg_mute_bridge: Optional[BgMuteBridge] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._injector = injector
        self._get_volumes = get_volumes
        self._bg_mute_bridge = bg_mute_bridge
        self._preview_wav = preview_wav
        self._preview_range = preview_range
        self.last_saved_id: Optional[str] = None

        self.setWindowTitle(t("manage_fx.window_title"))
        self.setWindowIcon(make_app_icon())
        self.resize(520, 480)
        self.setMinimumSize(440, 360)
        self.setStyleSheet(DARK_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel(t("manage_fx.title"))
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #F9FAFB;")
        new_btn = QPushButton(t("manage_fx.new_btn"))
        new_btn.setObjectName("Primary")
        new_btn.setToolTip(t("manage_fx.new_tooltip"))
        new_btn.clicked.connect(self._on_new)
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(new_btn)
        root.addLayout(hdr)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._host = QWidget()
        self._list_lay = QVBoxLayout(self._host)
        self._list_lay.setContentsMargins(0, 0, 4, 0)
        self._list_lay.setSpacing(6)
        self._list_lay.addStretch()
        self._scroll.setWidget(self._host)
        root.addWidget(self._scroll, 1)

        footer = QHBoxLayout()
        restore_btn = QPushButton(t("manage_fx.restore_btn"))
        restore_btn.setToolTip(t("manage_fx.restore_tooltip"))
        restore_btn.clicked.connect(self._on_restore_defaults)
        close_btn = QPushButton(t("common.done"))
        close_btn.clicked.connect(self.accept)
        footer.addWidget(restore_btn)
        footer.addStretch()
        footer.addWidget(close_btn)
        root.addLayout(footer)

        self._rebuild_list()

    def _rebuild_list(self) -> None:
        while self._list_lay.count() > 1:
            item = self._list_lay.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        effects_list = load_effects()
        insert_pos = 0

        active_hdr = QLabel(t("manage_fx.active_hdr", n=len(effects_list)))
        active_hdr.setAlignment(_text_align())
        active_hdr.setStyleSheet("color: #9CA3AF; font-size: 11px; font-weight: 700; padding: 2px 0;")
        self._list_lay.insertWidget(insert_pos, active_hdr)
        insert_pos += 1

        for fx in effects_list:
            card = QFrame()
            card.setObjectName("Card")
            row = QHBoxLayout(card)
            row.setContentsMargins(10, 8, 10, 8)
            row.setSpacing(8)

            info = QVBoxLayout()
            info.setSpacing(2)
            top_line = QHBoxLayout()
            top_line.setSpacing(6)
            disp_name = localize_effect_name(fx["id"], fx["name"])
            name_lbl = QLabel(disp_name)
            name_lbl.setAlignment(_text_align())
            name_lbl.setStyleSheet("font-weight: 700; font-size: 13px; color: #F4F4F5;")
            tag_txt = (
                t("manage_fx.tag_locked")
                if fx["id"] == "normal"
                else (t("manage_fx.tag_builtin") if fx.get("builtin") else t("manage_fx.tag_custom"))
            )
            tag_col = "#71717A" if fx.get("builtin") else "#89C2A4"
            tag_lbl = QLabel(tag_txt)
            tag_lbl.setStyleSheet(
                f"color: {tag_col}; background: #1B1B20; border: 1px solid #2A2A32; "
                "border-radius: 5px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
            )
            top_line.addWidget(name_lbl)
            top_line.addWidget(tag_lbl)
            top_line.addStretch()

            desc_lbl = QLabel(_describe_effect(fx))
            desc_lbl.setAlignment(_text_align())
            desc_lbl.setStyleSheet("color: #9A9AA2; font-size: 11px;")
            info.addLayout(top_line)
            info.addWidget(desc_lbl)
            row.addLayout(info, 1)

            if fx["id"] != "normal":
                edit_btn = QPushButton(t("common.edit"))
                edit_btn.setToolTip(t("manage_fx.edit_tooltip"))
                edit_btn.clicked.connect(lambda _=False, e=fx: self._on_edit(e))
                dup_btn = QPushButton(t("common.copy"))
                dup_btn.setToolTip(t("manage_fx.copy_tooltip"))
                dup_btn.clicked.connect(lambda _=False, e=fx: self._on_duplicate(e))
                del_btn = QPushButton("✕")
                del_btn.setObjectName("Danger")
                del_btn.setMinimumWidth(32)
                del_btn.setToolTip(t("manage_fx.delete_tooltip", name=disp_name))
                del_btn.clicked.connect(lambda _=False, e=fx: self._on_delete(e))
                row.addWidget(edit_btn)
                row.addWidget(dup_btn)
                row.addWidget(del_btn)

            self._list_lay.insertWidget(insert_pos, card)
            insert_pos += 1

        extras = available_library_effects(effects_list)
        if extras:
            lib_hdr = QLabel(t("manage_fx.more_hdr", n=len(extras)))
            lib_hdr.setAlignment(_text_align())
            lib_hdr.setStyleSheet("color: #9CA3AF; font-size: 11px; font-weight: 700; padding: 10px 0 2px 0;")
            self._list_lay.insertWidget(insert_pos, lib_hdr)
            insert_pos += 1

            for fx in extras:
                card = QFrame()
                card.setObjectName("Card")
                row = QHBoxLayout(card)
                row.setContentsMargins(10, 8, 10, 8)
                row.setSpacing(8)

                info = QVBoxLayout()
                info.setSpacing(2)
                disp_name = localize_effect_name(fx["id"], fx["name"])
                name_lbl = QLabel(disp_name)
                name_lbl.setAlignment(_text_align())
                name_lbl.setStyleSheet("font-weight: 600; font-size: 13px; color: #D4D4D8;")
                desc_lbl = QLabel(_describe_effect(fx))
                desc_lbl.setAlignment(_text_align())
                desc_lbl.setStyleSheet("color: #8B8B96; font-size: 11px;")
                info.addWidget(name_lbl)
                info.addWidget(desc_lbl)
                row.addLayout(info, 1)

                add_btn = QPushButton(t("manage_fx.add_btn"))
                add_btn.setObjectName("Accent")
                add_btn.setToolTip(t("manage_fx.add_tooltip", name=disp_name))
                add_btn.clicked.connect(lambda _=False, eid=fx["id"]: self._on_add_library(eid))
                row.addWidget(add_btn)

                self._list_lay.insertWidget(insert_pos, card)
                insert_pos += 1

    def _on_add_library(self, effect_id: str) -> None:
        try:
            saved, _all = add_library_effect(effect_id)
        except Exception as exc:
            QMessageBox.warning(self, t("manage_fx.err_add_title"), str(exc))
            return
        self.last_saved_id = saved["id"]
        self._rebuild_list()
        self.effects_changed.emit()

    def _open_builder(self, effect: Optional[dict] = None, duplicate: bool = False) -> None:
        dlg = EffectBuilderDialog(
            self._injector,
            self._get_volumes,
            preview_wav=self._preview_wav,
            preview_range=self._preview_range,
            effect=effect,
            duplicate=duplicate,
            bg_mute_bridge=self._bg_mute_bridge,
            parent=self,
        )
        ensure_on_screen(dlg)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.saved_effect:
            self.last_saved_id = dlg.saved_effect["id"]
            self._rebuild_list()
            self.effects_changed.emit()

    def _on_new(self) -> None:
        self._open_builder(effect=None, duplicate=False)

    def _on_edit(self, fx: dict) -> None:
        self._open_builder(effect=fx, duplicate=False)

    def _on_duplicate(self, fx: dict) -> None:
        self._open_builder(effect=fx, duplicate=True)

    def _on_delete(self, fx: dict) -> None:
        disp_name = localize_effect_name(fx["id"], fx["name"])
        ans = QMessageBox.question(
            self,
            t("manage_fx.delete_confirm_title"),
            t("manage_fx.delete_confirm_body", name=disp_name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            delete_effect(fx["id"])
        except Exception as exc:
            QMessageBox.warning(self, t("manage_fx.err_delete_title"), str(exc))
            return
        self._rebuild_list()
        self.effects_changed.emit()

    def _on_restore_defaults(self) -> None:
        restore_default_effects()
        self._rebuild_list()
        self.effects_changed.emit()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not getattr(self, "_dark_titlebar_applied", False):
            self._dark_titlebar_applied = True
            apply_dark_titlebar(self)


class MiniWaveformWidget(QWidget):
    """Compact HiDPI mini-waveform for a channel row with interactive draggable playhead scrubbing."""

    seek_started = Signal(float)
    seek_moved = Signal(float)
    seek_released = Signal(float)

    _BG = QColor("#141618")
    _BORDER = QPen(QColor("#191b1e"), 1)
    _MID = QPen(QColor("#25272b"), 1)
    _BAR_ACTIVE = QColor("#f2f3f5")
    _BAR_MUTED = QColor("#4d525c")
    _PLAYHEAD_COLOR = QColor("#ff6229")
    _PLAYHEAD = QPen(_PLAYHEAD_COLOR, 2)

    def __init__(self, peaks: np.ndarray, checked: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.setFixedHeight(36)
        self.setMinimumWidth(160)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._peaks = np.asarray(peaks, dtype=np.float32)
        self._checked = bool(checked)
        self._play_frac: Optional[float] = None
        self._dragging = False
        self._pad_x = 6
        self._cache: Optional[QPixmap] = None
        self._cache_key: Optional[tuple[int, int, int, bool]] = None

    def set_checked_style(self, checked: bool) -> None:
        if self._checked != bool(checked):
            self._checked = bool(checked)
            self._cache = None
            self.update()

    def release_cache(self) -> None:
        self._cache = None
        self._cache_key = None

    def set_playhead_fraction(self, frac: Optional[float]) -> None:
        self._play_frac = frac
        self.update()

    def playhead_fraction(self) -> Optional[float]:
        return self._play_frac

    def is_scrubbing(self) -> bool:
        return self._dragging

    def _x_to_frac(self, x: float) -> float:
        usable_w = max(1, self.width() - 2 * self._pad_x)
        return max(0.0, min(1.0, (x - self._pad_x) / usable_w))

    def _frac_to_x(self, frac: float) -> float:
        usable_w = max(1, self.width() - 2 * self._pad_x)
        return self._pad_x + max(0.0, min(1.0, frac)) * usable_w

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._dragging = True
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        frac = self._x_to_frac(event.position().x())
        self._play_frac = frac
        self.update()
        self.seek_started.emit(frac)

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        if self._dragging:
            frac = self._x_to_frac(x)
            self._play_frac = frac
            self.update()
            self.seek_moved.emit(frac)
            return
        if self._play_frac is not None and abs(x - self._frac_to_x(self._play_frac)) <= 7:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        if not self._dragging:
            return
        self._dragging = False
        frac = self._x_to_frac(event.position().x())
        self._play_frac = frac
        self.update()
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.seek_released.emit(frac)

    def _ensure_cache(self) -> None:
        w, h = max(1, self.width()), max(1, self.height())
        dpr = max(1.0, float(self.devicePixelRatioF()))
        key = (w, h, int(round(dpr * 100)), self._checked)
        if self._cache_key == key and self._cache is not None:
            return
        pm = QPixmap(max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(self._BG)
        p.setPen(self._BORDER)
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 6.0, 6.0)
        mid_y = h / 2.0
        pad_x = self._pad_x
        p.setPen(self._MID)
        p.drawLine(pad_x, int(round(mid_y)), w - pad_x, int(round(mid_y)))
        n = len(self._peaks)
        usable_w = max(1, w - 2 * pad_x)
        if n > 0:
            step = usable_w / n
            bar_w = max(1.2, step * 0.65)
            max_amp = max(2.0, (h - 10) / 2.0)
            p.setBrush(self._BAR_ACTIVE if self._checked else self._BAR_MUTED)
            p.setPen(Qt.PenStyle.NoPen)
            for i in range(n):
                bx = pad_x + i * step
                bh = max(2.0, float(self._peaks[i]) * max_amp * 2.0)
                p.drawRoundedRect(QRectF(bx, mid_y - bh / 2.0, bar_w, bh), 1.0, 1.0)
        p.end()
        self._cache = pm
        self._cache_key = key

    def paintEvent(self, event) -> None:
        self._ensure_cache()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._cache is not None:
            p.drawPixmap(0, 0, self._cache)
        if self._play_frac is not None:
            px = self._frac_to_x(self._play_frac)
            p.setPen(self._PLAYHEAD)
            p.drawLine(int(round(px)), 3, int(round(px)), self.height() - 3)
            p.setBrush(self._PLAYHEAD_COLOR)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(px - 3.0, self.height() - 8.0, 6.0, 6.0))


class ChannelPickerDialog(QDialog):
    """Fast F9 Channel Picker Dashboard: multi-select audible apps/mic, preview, and jump to Trim."""

    channels_confirmed = Signal(list)  # list[str] of selected channel keys
    preview_done = Signal(int)

    _BADGE_STYLES: dict[str, tuple[str, str]] = {
        "game_voice": ("picker.badge_game_voice", "background: #132A26; color: #5EEAD4; border: 1px solid #1F5B50;"),
        "game": ("picker.badge_game", "background: #18231F; color: #89C2A4; border: 1px solid #2A4037;"),
        "app": ("picker.badge_app", "background: #1C1C22; color: #A1A1AA; border: 1px solid #2D2D36;"),
        "mic": ("picker.badge_mic", "background: #2E2417; color: #E2C08D; border: 1px solid #4F3D24;"),
        "system": ("picker.badge_system", "background: #172554; color: #93C5FD; border: 1px solid #1E3A8A;"),
    }

    def __init__(
        self,
        snapshot: CaptureSnapshot,
        injector: MicInjector,
        get_volumes: Callable[[], tuple[bool, float, float]],
        *,
        initial_selected: Optional[list[str]] = None,
        bg_mute_bridge: Optional[BgMuteBridge] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._snapshot = snapshot
        self._injector = injector
        self._get_volumes = get_volumes
        self._bg_mute_bridge = bg_mute_bridge

        self.setWindowTitle(t("picker.window_title"))
        self.setWindowIcon(make_app_icon())
        self.setStyleSheet(DARK_QSS)

        self._rows: dict[str, tuple[QCheckBox, MiniWaveformWidget, QPushButton, ChannelClip]] = {}
        self._playing_key: Optional[str] = None
        self._play_seq = 0
        self._play_started_at = 0.0
        self._play_dur_s = 0.0
        self._last_scrub_ts = 0.0

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(33)
        self._play_timer.timeout.connect(self._tick_playhead)
        self.preview_done.connect(self._on_preview_done)

        valid_keys = {c.key for c in snapshot.channels}
        if initial_selected is not None:
            prechecked = [k for k in initial_selected if k in valid_keys]
            if not prechecked:
                prechecked = snapshot.default_selected_keys()
        else:
            prechecked = snapshot.default_selected_keys()
        prechecked_set = set(prechecked)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        title = QLabel(t("picker.title"))
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #F9FAFB;")
        n_ch = len(snapshot.channels)
        sub_txt = (
            t("picker.subtitle_one", dur=snapshot.duration_s)
            if n_ch == 1
            else t("picker.subtitle_many", dur=snapshot.duration_s, n=n_ch)
        )
        sub = QLabel(sub_txt)
        sub.setAlignment(_text_align())
        sub.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(sub)
        if self._bg_mute_bridge is not None:
            self._bg_mute_ctrl = BgMuteControl(self._bg_mute_bridge, self)
            hdr.addWidget(self._bg_mute_ctrl)
        root.addLayout(hdr)

        # Channel list
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        host = QWidget()
        list_lay = QVBoxLayout(host)
        list_lay.setContentsMargins(0, 0, 4, 0)
        list_lay.setSpacing(8)

        for ch in snapshot.channels:
            is_checked = ch.key in prechecked_set
            card = QFrame()
            card.setObjectName("Card")
            row = QHBoxLayout(card)
            row.setContentsMargins(12, 8, 12, 8)
            row.setSpacing(10)

            chk = QCheckBox()
            chk.setChecked(is_checked)
            chk.setToolTip(t("picker.chk_tooltip", name=ch.name))

            name_col = QVBoxLayout()
            name_col.setSpacing(3)
            name_lbl = QLabel(ch.name)
            name_lbl.setAlignment(_text_align())
            name_lbl.setStyleSheet("font-weight: 700; font-size: 13px; color: #F4F4F5;")
            name_lbl.setMinimumWidth(112)
            name_lbl.setMaximumWidth(155)

            badge_key, badge_css = self._BADGE_STYLES.get(ch.kind, self._BADGE_STYLES["app"])
            badge = QLabel(t(badge_key))
            badge.setMinimumWidth(52)
            badge.setMaximumWidth(74)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet(f"{badge_css} border-radius: 5px; padding: 1px 6px; font-size: 10px; font-weight: 600;")
            name_col.addWidget(name_lbl)
            name_col.addWidget(badge)

            mini = MiniWaveformWidget(ch.mini_peaks, checked=is_checked)
            mini.setToolTip(t("picker.wave_tooltip"))
            mini.seek_started.connect(lambda f, k=ch.key: self._on_mini_seek_started(k, f))
            mini.seek_moved.connect(lambda f, k=ch.key: self._on_mini_seek_moved(k, f))
            mini.seek_released.connect(lambda f, k=ch.key: self._on_mini_seek_released(k, f))

            prev_btn = QPushButton(t("common.preview"))
            prev_btn.setFixedWidth(92)
            prev_btn.setToolTip(t("picker.preview_tooltip"))
            prev_btn.clicked.connect(lambda _=False, k=ch.key: self._toggle_preview(k))

            chk.toggled.connect(lambda state, m=mini: (m.set_checked_style(state), self._update_confirm_btn()))

            row.addWidget(chk)
            row.addLayout(name_col)
            row.addWidget(mini, 1)
            row.addWidget(prev_btn)
            list_lay.addWidget(card)

            self._rows[ch.key] = (chk, mini, prev_btn, ch)

        list_lay.addStretch()
        scroll.setWidget(host)
        root.addWidget(scroll, 1)

        # Footer
        footer = QHBoxLayout()
        footer.setSpacing(8)
        hint = QLabel(t("picker.hint"))
        hint.setAlignment(_text_align())
        hint.setStyleSheet("color: #71717A; font-size: 11px;")
        cancel_btn = QPushButton(t("common.cancel"))
        cancel_btn.clicked.connect(self.reject)
        self._confirm_btn = QPushButton()
        self._confirm_btn.setObjectName("Primary")
        self._confirm_btn.setToolTip(t("picker.confirm_tooltip"))
        self._confirm_btn.setDefault(True)
        self._confirm_btn.setAutoDefault(True)
        self._confirm_btn.setMinimumHeight(34)
        self._confirm_btn.clicked.connect(self._on_confirm)

        footer.addWidget(hint)
        footer.addStretch()
        footer.addWidget(cancel_btn)
        footer.addWidget(self._confirm_btn)
        root.addLayout(footer)

        est_h = min(560, max(210, 126 + n_ch * 68))
        self.resize(660, est_h)
        self.setMinimumWidth(520)
        self._update_confirm_btn()
        self._confirm_btn.setFocus()

    def selected_keys(self) -> list[str]:
        return [k for k, (chk, _m, _b, _c) in self._rows.items() if chk.isChecked()]

    def _update_confirm_btn(self) -> None:
        n = len(self.selected_keys())
        self._confirm_btn.setText(t("picker.confirm_btn", n=n))
        self._confirm_btn.setEnabled(n > 0)

    def _start_channel_preview(self, key: str, start_frac: float = 0.0, *, start_timer: bool = True) -> None:
        if self._playing_key and self._playing_key != key:
            self._reset_preview_ui()
        row = self._rows.get(key)
        if row is None:
            return
        _chk, mini, btn, ch = row
        _mon, mon_vol, _mic_vol = self._get_volumes()
        dur = max(0.05, len(ch.audio) / float(ch.sample_rate))
        frac = max(0.0, min(1.0, float(start_frac)))
        start_sec = min(max(0.0, dur - 0.02), frac * dur)
        self._play_seq += 1
        seq = self._play_seq
        self._playing_key = key
        self._play_dur_s = dur
        self._play_started_at = time.monotonic() - start_sec
        if btn.objectName() != "Danger":
            btn.setText(t("common.stop"))
            btn.setObjectName("Danger")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        mini.set_playhead_fraction(frac)
        if start_timer:
            self._play_timer.start()
        else:
            self._play_timer.stop()
        self._injector.play_array(
            ch.audio,
            ch.sample_rate,
            volume=mon_vol,
            send_to_mic=False,
            monitor_enabled=True,
            start_sec=start_sec,
            on_done=lambda s=seq: self.preview_done.emit(s),
        )

    def _toggle_preview(self, key: str) -> None:
        if self._playing_key == key:
            self.stop_preview()
            return
        self._start_channel_preview(key, 0.0, start_timer=True)

    def _on_mini_seek_started(self, key: str, frac: float) -> None:
        self._last_scrub_ts = time.monotonic()
        self._start_channel_preview(key, frac, start_timer=False)

    def _on_mini_seek_moved(self, key: str, frac: float) -> None:
        self._play_timer.stop()
        now = time.monotonic()
        if self._playing_key != key or (now - self._last_scrub_ts) >= 0.09:
            self._last_scrub_ts = now
            self._start_channel_preview(key, frac, start_timer=False)

    def _on_mini_seek_released(self, key: str, frac: float) -> None:
        self._last_scrub_ts = time.monotonic()
        self._start_channel_preview(key, frac, start_timer=True)

    def _tick_playhead(self) -> None:
        if not self._playing_key or self._playing_key not in self._rows:
            self._play_timer.stop()
            return
        _chk, mini, _btn, _ch = self._rows[self._playing_key]
        if mini.is_scrubbing():
            return
        elapsed = time.monotonic() - self._play_started_at
        frac = min(1.0, max(0.0, elapsed / self._play_dur_s)) if self._play_dur_s > 0 else 1.0
        mini.set_playhead_fraction(frac)
        if frac >= 1.0:
            self._play_timer.stop()

    def _reset_preview_ui(self) -> None:
        self._play_timer.stop()
        key = self._playing_key
        self._playing_key = None
        if key and key in self._rows:
            _chk, mini, btn, _ch = self._rows[key]
            mini.set_playhead_fraction(None)
            btn.setText(t("common.preview"))
            btn.setObjectName("")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def stop_preview(self) -> None:
        self._play_seq += 1
        self._injector.stop()
        self._reset_preview_ui()

    def _on_preview_done(self, seq: int) -> None:
        if seq != self._play_seq:
            return
        self._reset_preview_ui()

    def _on_confirm(self) -> None:
        keys = self.selected_keys()
        if not keys:
            return
        self.stop_preview()
        self.channels_confirmed.emit(keys)
        self.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self._confirm_btn.isEnabled():
                self._on_confirm()
                return
        super().keyPressEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not getattr(self, "_dark_titlebar_applied", False):
            self._dark_titlebar_applied = True
            apply_dark_titlebar(self)

    def _release_waveform_caches(self) -> None:
        for _chk, mini, _btn, _ch in self._rows.values():
            mini.release_cache()
        QPixmapCache.clear()
        gc.collect()

    def closeEvent(self, event) -> None:
        self.stop_preview()
        self._release_waveform_caches()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self.stop_preview()
        self._release_waveform_caches()
        super().done(result)


class TrimDialog(QDialog):
    """Instant capture / edit popup for trimming, previewing effects, sending to mic, and saving."""

    clip_saved = Signal(object)  # ClipEntry
    playback_done = Signal(int)

    def __init__(
        self,
        source_wav: Path,
        injector: MicInjector,
        get_volumes: Callable[[], tuple[bool, float, float]],
        existing_clip: Optional[ClipEntry] = None,
        on_change_channels: Optional[Callable[[], None]] = None,
        channel_summary: Optional[str] = None,
        channel_count: int = 0,
        default_name: Optional[str] = None,
        buffer_seconds: Optional[int] = None,
        import_name: Optional[str] = None,
        initial_start: Optional[float] = None,
        initial_end: Optional[float] = None,
        initial_effect_id: Optional[str] = None,
        has_raw_source: bool = False,
        selected_keys: Optional[list[str]] = None,
        bg_mute_bridge: Optional[BgMuteBridge] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("trim.window_title"))
        self.setWindowIcon(make_app_icon())
        self.resize(680, 440)
        self.setStyleSheet(DARK_QSS)

        self._source_wav = source_wav
        self._injector = injector
        self._get_volumes = get_volumes
        self._bg_mute_bridge = bg_mute_bridge
        self._existing = existing_clip
        self._on_change_channels = on_change_channels
        self._channel_count = int(channel_count)
        self._has_raw_source = bool(has_raw_source)
        self._selected_keys = list(selected_keys) if selected_keys else []

        self._tmp_dir = paths.temp_dir()
        self._created_temps: list[Path] = []
        self._cache_key: Optional[tuple[int, int, str, str]] = None
        self._rendered_wav: Optional[Path] = None
        self._rendered_dur_s: Optional[float] = None
        self._worker_thread: Optional[QThread] = None
        self._worker: Optional[_RenderWorker] = None
        self._pending_key: Optional[tuple[int, int, str, str]] = None
        self._pending_then: Optional[Callable[[Path], None]] = None
        self._queued_then: Optional[Callable[[Path], None]] = None
        self._effects: list[dict] = []
        self._current_effect_id = "normal"

        audio, sr = read_wav(source_wav)
        self._duration_s = max(0.1, len(audio) / float(sr))
        peaks = compute_waveform_peaks(audio, bins=220)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        self._change_channels_btn: Optional[QPushButton] = None
        if on_change_channels is not None:
            btn_txt = (
                t("trim.change_channels_count", n=self._channel_count)
                if self._channel_count > 0
                else t("trim.change_channels")
            )
            self._change_channels_btn = QPushButton(btn_txt)
            self._change_channels_btn.setObjectName("ChangeChannelsBtn")
            buf_hint = t("main.buffer_preset", n=int(buffer_seconds) if buffer_seconds else int(round(self._duration_s)))
            self._change_channels_btn.setToolTip(t("trim.change_channels_tooltip", dur=buf_hint))
            self._change_channels_btn.clicked.connect(self._handle_change_channels)
            hdr.addWidget(self._change_channels_btn)

        if existing_clip:
            title_txt = t("trim.title_edit")
        elif import_name:
            title_txt = t("trim.title_import", name=import_name)
        elif channel_summary:
            title_txt = t("trim.title_trim", summary=channel_summary)
        else:
            buf_lbl = int(buffer_seconds) if buffer_seconds else int(round(self._duration_s))
            title_txt = t("trim.title_capture", n=buf_lbl)
        title = QLabel(title_txt)
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #f2f3f5;")
        self._range_lbl = QLabel()
        self._range_lbl.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self._range_lbl.setStyleSheet(f"color: #65d692; font-family: {_MONO_FONT}; font-size: 12px;")
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(self._range_lbl)
        root.addLayout(hdr)

        # Waveform
        self._waveform = WaveformWidget()
        self._waveform.setToolTip(t("trim.waveform_tooltip"))
        self._waveform.range_changed.connect(self._on_range_changed)
        self._waveform.playhead_scrubbed.connect(self._on_waveform_scrubbed)
        self._waveform.playhead_scrub_finished.connect(self._on_waveform_scrub_finished)
        self._waveform.set_audio(peaks, self._duration_s)
        if self._has_raw_source:
            start_val = 0.0 if initial_start is None else max(0.0, min(float(initial_start), max(0.0, self._duration_s - 0.1)))
            if initial_end is None or float(initial_end) <= start_val:
                start_val = 0.0
                end_val = self._duration_s
            else:
                end_val = max(start_val + 0.1, min(float(initial_end), self._duration_s))
            self._waveform.set_range(start_val, end_val)
        root.addWidget(self._waveform)

        # Voice Effect selector (clean dropdown + quick-picks + New / Manage)
        fx_hdr = QHBoxLayout()
        fx_hdr.setSpacing(8)
        fx_lbl = QLabel(t("trim.fx_section"))
        fx_lbl.setStyleSheet("color: #9CA3AF; font-size: 12px; font-weight: 600;")
        self._reset_btn = QPushButton(t("trim.reset_original"))
        self._reset_btn.setToolTip(t("trim.reset_original_tooltip"))
        self._reset_btn.clicked.connect(self._on_reset_original)
        fx_hdr.addWidget(fx_lbl)
        fx_hdr.addStretch()
        fx_hdr.addWidget(self._reset_btn)
        root.addLayout(fx_hdr)

        fx_sel_row = QHBoxLayout()
        fx_sel_row.setSpacing(8)
        self._effect_combo = QComboBox()
        self._effect_combo.setMinimumWidth(220)
        self._effect_combo.view().setMinimumWidth(280)
        self._effect_combo.setToolTip(t("trim.fx_combo_tooltip"))
        self._effect_combo.currentIndexChanged.connect(self._on_effect_combo_changed)

        self._new_fx_btn = QPushButton(t("trim.new_fx_btn"))
        self._new_fx_btn.setToolTip(t("trim.new_fx_tooltip"))
        self._new_fx_btn.clicked.connect(self._on_new_effect)

        self._manage_fx_btn = QPushButton(t("trim.manage_fx_btn"))
        self._manage_fx_btn.setToolTip(t("trim.manage_fx_tooltip"))
        self._manage_fx_btn.clicked.connect(self._on_manage_effects)

        fx_sel_row.addWidget(self._effect_combo, 1)
        fx_sel_row.addWidget(self._new_fx_btn)
        fx_sel_row.addWidget(self._manage_fx_btn)
        root.addLayout(fx_sel_row)

        self._quick_row = QHBoxLayout()
        self._quick_row.setSpacing(6)
        self._preset_btns: dict[str, QPushButton] = {}
        root.addLayout(self._quick_row)

        # When editing a raw source, restore saved effect; otherwise default to "normal" to avoid double-applying.
        init_fx = (initial_effect_id or "normal") if self._has_raw_source else "normal"
        self.reload_effects(select_id=init_fx)

        # Playback actions
        play_row = QHBoxLayout()
        self._play_btn = QPushButton(t("trim.play_preview_btn"))
        self._play_btn.setIcon(_svg_icon("play", "#f2f3f5", 13))
        self._play_btn.setIconSize(QSize(13, 13))
        self._play_btn.setToolTip(t("trim.play_preview_tooltip"))
        self._play_btn.clicked.connect(self._on_play_preview)
        self._send_btn = QPushButton(t("trim.send_mic_btn"))
        self._send_btn.setObjectName("Accent")
        self._send_btn.setIcon(_svg_icon("mic", "#65d692", 13))
        self._send_btn.setIconSize(QSize(13, 13))
        self._send_btn.setToolTip(t("trim.send_mic_tooltip"))
        self._send_btn.clicked.connect(self._on_send_to_mic)
        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet(f"color: #b4b9c2; font-family: {_MONO_FONT}; font-size: 11px;")

        play_row.addWidget(self._play_btn)
        play_row.addWidget(self._send_btn)
        if self._bg_mute_bridge is not None:
            self._bg_mute_ctrl = BgMuteControl(self._bg_mute_bridge, self)
            play_row.addWidget(self._bg_mute_ctrl)
        play_row.addSpacing(8)
        play_row.addWidget(self._status_lbl, 1)
        root.addLayout(play_row)

        # Save bar
        save_card = QFrame()
        save_card.setObjectName("Card")
        save_lay = QHBoxLayout(save_card)
        save_lay.setContentsMargins(10, 10, 10, 10)

        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText(t("trim.name_placeholder"))
        if existing_clip:
            self._name_edit.setText(existing_clip.name)
        elif default_name:
            self._name_edit.setText(default_name)
        else:
            self._name_edit.setText(f"Clip {time.strftime('%H-%M-%S')}")

        self._hotkey_btn = HotkeyCaptureButton(existing_clip.hotkey if existing_clip else "")
        self._hotkey_btn.setToolTip(t("trim.hotkey_tooltip"))
        self._save_btn = QPushButton(t("trim.save_btn"))
        self._save_btn.setObjectName("Primary")
        self._save_btn.setToolTip(t("trim.save_tooltip"))
        self._save_btn.clicked.connect(self._on_save)

        save_lay.addWidget(QLabel(t("trim.name_label")))
        save_lay.addWidget(self._name_edit, 1)
        save_lay.addWidget(QLabel(t("trim.hotkey_label")))
        save_lay.addWidget(self._hotkey_btn)
        save_lay.addWidget(self._save_btn)
        root.addWidget(save_card)

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(30)
        self._play_timer.timeout.connect(self._tick_playhead)
        self._play_started_at = 0.0
        self._play_start_s = 0.0
        self._play_end_s = 0.0
        self._play_dur_s = 0.0
        self._play_seq = 0
        self._is_playing = False
        self._is_preview_playing = False
        self._scrub_was_playing = False
        self._last_scrub_seek_ts = 0.0
        self.playback_done.connect(self._on_playback_done)

    def _handle_change_channels(self) -> None:
        self._on_stop()
        if self._on_change_channels is not None:
            self._on_change_channels()

    def _on_range_changed(self, start_s: float, end_s: float) -> None:
        dur = max(0.0, end_s - start_s)
        self._range_lbl.setText(ltr(t("trim.range_label", start=start_s, end=end_s, dur=dur)))

    def _current_effect(self) -> dict:
        for fx in self._effects:
            if fx["id"] == self._current_effect_id:
                return fx
        return self._effects[0]

    def reload_effects(self, select_id: Optional[str] = None) -> None:
        """Reload effects.json and refresh dropdown + quick-pick pills live."""
        self._effects = load_effects()
        target_id = select_id if select_id is not None else self._current_effect_id
        if not any(fx["id"] == target_id for fx in self._effects):
            target_id = "normal"
        self._current_effect_id = target_id

        self._effect_combo.blockSignals(True)
        self._effect_combo.clear()
        for fx in self._effects:
            self._effect_combo.addItem(localize_effect_name(fx["id"], fx["name"]), fx["id"])
        cidx = self._effect_combo.findData(target_id)
        self._effect_combo.setCurrentIndex(cidx if cidx >= 0 else 0)
        self._effect_combo.blockSignals(False)

        while self._quick_row.count():
            item = self._quick_row.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        self._preset_btns.clear()

        by_id = {fx["id"]: fx for fx in self._effects}
        picks: list[dict] = [by_id[eid] for eid in QUICK_PICK_IDS if eid in by_id]
        for fx in self._effects:
            if len(picks) >= 5:
                break
            if fx not in picks:
                picks.append(fx)
        for fx in picks[:5]:
            btn = QPushButton(localize_effect_name(fx["id"], fx["name"]))
            btn.setObjectName("PresetBtn")
            btn.setCheckable(True)
            btn.setChecked(fx["id"] == self._current_effect_id)
            btn.clicked.connect(lambda _=False, eid=fx["id"]: self._select_effect(eid))
            self._preset_btns[fx["id"]] = btn
            self._quick_row.addWidget(btn)
        self._quick_row.addStretch()

    def _select_effect(self, effect_id: str) -> None:
        self._current_effect_id = effect_id
        self._effect_combo.blockSignals(True)
        idx = self._effect_combo.findData(effect_id)
        if idx >= 0:
            self._effect_combo.setCurrentIndex(idx)
        self._effect_combo.blockSignals(False)
        for eid, btn in self._preset_btns.items():
            btn.setChecked(eid == effect_id)
        self._restart_preview()

    def _on_effect_combo_changed(self) -> None:
        eid = self._effect_combo.currentData()
        if eid:
            self._select_effect(str(eid))

    def _on_new_effect(self) -> None:
        self._on_stop()
        s, e = self._waveform.trim_range()
        dlg = EffectBuilderDialog(
            self._injector,
            self._get_volumes,
            preview_wav=self._source_wav,
            preview_range=(s, e),
            bg_mute_bridge=self._bg_mute_bridge,
            parent=self,
        )
        ensure_on_screen(dlg)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.saved_effect:
            self.reload_effects(select_id=dlg.saved_effect["id"])

    def _on_manage_effects(self) -> None:
        self._on_stop()
        s, e = self._waveform.trim_range()
        dlg = ManageEffectsDialog(
            self._injector,
            self._get_volumes,
            preview_wav=self._source_wav,
            preview_range=(s, e),
            bg_mute_bridge=self._bg_mute_bridge,
            parent=self,
        )
        dlg.effects_changed.connect(lambda: self.reload_effects(select_id=dlg.last_saved_id))
        ensure_on_screen(dlg)
        dlg.exec()
        self.reload_effects(select_id=dlg.last_saved_id)

    def _current_key(self) -> tuple[int, int, str, str]:
        s, e = self._waveform.trim_range()
        fx = self._current_effect()
        sig = resolve_effect_filter(fx, 48000) or ""
        return (int(round(s * 1000)), int(round(e * 1000)), fx["id"], sig)

    def _ensure_rendered(self, then: Callable[[Path], None]) -> None:
        key = self._current_key()
        if key == self._cache_key and self._rendered_wav and self._rendered_wav.is_file():
            then(self._rendered_wav)
            return
        if self._worker_thread and self._worker_thread.isRunning():
            self._queued_then = then
            return

        s, e = self._waveform.trim_range()
        out_wav = self._tmp_dir / f"preview_{uuid.uuid4().hex[:8]}.wav"
        self._created_temps.append(out_wav)
        self._set_busy(True, t("trim.status_processing"))

        self._pending_key = key
        self._pending_then = then

        thread = QThread(self)
        worker = _RenderWorker(
            self._source_wav,
            out_wav,
            self._current_effect_id,
            s,
            e,
            effects_list=self._effects,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_render_finished, Qt.ConnectionType.QueuedConnection)
        self._worker_thread = thread
        self._worker = worker
        thread.start()

    @Slot(str, str)
    def _on_render_finished(self, path_str: str, err: str) -> None:
        thread = self._worker_thread
        if thread is not None:
            thread.quit()
            thread.wait(2000)
        self._worker_thread = None
        self._worker = None
        then = self._pending_then
        key = self._pending_key
        queued = self._queued_then
        self._pending_then = None
        self._pending_key = None
        self._queued_then = None
        self._set_busy(False, "")
        if err:
            if queued is not None:
                self._ensure_rendered(queued)
                return
            QMessageBox.warning(self, t("trim.err_ffmpeg_title"), err)
            return
        self._cache_key = key
        prev_wav = self._rendered_wav
        self._rendered_wav = Path(path_str)
        self._rendered_dur_s = None
        if prev_wav and prev_wav != self._rendered_wav and prev_wav.is_file():
            try:
                prev_wav.unlink()
            except OSError:
                pass
        if queued is not None:
            self._ensure_rendered(queued)
            return
        if then is not None:
            then(self._rendered_wav)

    def _set_busy(self, busy: bool, msg: str) -> None:
        self._play_btn.setDisabled(busy)
        self._send_btn.setDisabled(busy)
        self._save_btn.setDisabled(busy)
        self._new_fx_btn.setDisabled(busy)
        self._manage_fx_btn.setDisabled(busy)
        self._status_lbl.setText(msg)

    def _wav_duration_s(self, wav: Path) -> float:
        if wav == self._rendered_wav and self._rendered_dur_s is not None:
            return self._rendered_dur_s
        start_s, end_s = self._waveform.trim_range()
        try:
            dur = max(0.05, probe_wav_duration(wav))
        except Exception:
            dur = max(0.05, end_s - start_s)
        if wav == self._rendered_wav:
            self._rendered_dur_s = dur
        return dur

    def _map_waveform_sec_to_rendered_offset(self, sec: float, rendered_dur: float) -> float:
        start_s, end_s = self._waveform.trim_range()
        span = max(1e-6, end_s - start_s)
        clamped = max(start_s, min(end_s, float(sec)))
        frac = (clamped - start_s) / span
        return max(0.0, min(max(0.0, rendered_dur - 0.02), frac * rendered_dur))

    def _start_playhead(self, wav: Path, *, offset_s: float = 0.0, start_timer: bool = True) -> None:
        start_s, end_s = self._waveform.trim_range()
        dur = self._wav_duration_s(wav)
        clamped_off = max(0.0, min(dur, float(offset_s)))
        frac = clamped_off / dur if dur > 0 else 0.0
        self._play_start_s = start_s
        self._play_end_s = end_s
        self._play_dur_s = dur
        self._play_started_at = time.monotonic() - clamped_off
        self._waveform.set_playhead(start_s + frac * (end_s - start_s))
        if start_timer:
            self._play_timer.start()
        else:
            self._play_timer.stop()

    def _tick_playhead(self) -> None:
        if self._waveform.is_scrubbing():
            return
        elapsed = time.monotonic() - self._play_started_at
        frac = min(1.0, max(0.0, elapsed / self._play_dur_s)) if self._play_dur_s > 0 else 1.0
        pos = self._play_start_s + frac * (self._play_end_s - self._play_start_s)
        self._waveform.set_playhead(pos)
        if frac >= 1.0:
            self._play_timer.stop()

    def _stop_playhead(self) -> None:
        self._play_timer.stop()
        self._waveform.set_playhead(None)

    def _sync_play_button(self) -> None:
        if self._is_playing:
            self._play_btn.setText(t("common.stop"))
            self._play_btn.setIcon(_svg_icon("stop", "#f28c8c", 13))
            self._play_btn.setToolTip(t("trim.stop_tooltip"))
            self._play_btn.setObjectName("Danger")
        else:
            self._play_btn.setText(t("trim.play_preview_btn"))
            self._play_btn.setIcon(_svg_icon("play", "#f2f3f5", 13))
            self._play_btn.setToolTip(t("trim.play_preview_tooltip"))
            self._play_btn.setObjectName("")
        self._play_btn.style().unpolish(self._play_btn)
        self._play_btn.style().polish(self._play_btn)

    def _on_playback_done(self, seq: int) -> None:
        if seq != self._play_seq:
            return
        self._is_playing = False
        self._is_preview_playing = False
        self._stop_playhead()
        self._sync_play_button()
        self._status_lbl.setText("")

    def _play_preview_from(self, target_sec: float, *, start_timer: bool = True) -> None:
        def play(wav: Path) -> None:
            _mon, mon_vol, _mic_vol = self._get_volumes()
            dur = self._wav_duration_s(wav)
            offset = self._map_waveform_sec_to_rendered_offset(target_sec, dur)
            self._play_seq += 1
            seq = self._play_seq
            self._is_playing = True
            self._is_preview_playing = True
            self._sync_play_button()
            self._status_lbl.setText(t("trim.status_playing"))
            self._start_playhead(wav, offset_s=offset, start_timer=start_timer)
            self._injector.play_wav(
                wav,
                volume=mon_vol,
                send_to_mic=False,
                monitor_enabled=True,
                start_sec=offset,
                on_done=lambda s=seq: self.playback_done.emit(s),
            )

        self._ensure_rendered(play)

    def _restart_preview(self) -> None:
        if self._is_playing:
            self._play_seq += 1
            self._is_playing = False
            self._is_preview_playing = False
            self._scrub_was_playing = False
            self._injector.stop()
            self._stop_playhead()
            self._sync_play_button()
        start_s, _end_s = self._waveform.trim_range()
        self._play_preview_from(start_s, start_timer=True)

    def _on_waveform_scrubbed(self, sec: float) -> None:
        self._play_timer.stop()
        if self._is_preview_playing:
            self._scrub_was_playing = True
        self._status_lbl.setText(t("trim.status_scrubbing", sec=sec))
        if self._scrub_was_playing and self._current_key() == self._cache_key and self._rendered_wav and self._rendered_wav.is_file():
            now = time.monotonic()
            if (now - self._last_scrub_seek_ts) >= 0.09:
                self._last_scrub_seek_ts = now
                self._play_preview_from(sec, start_timer=False)

    def _on_waveform_scrub_finished(self, sec: float) -> None:
        self._scrub_was_playing = False
        self._last_scrub_seek_ts = time.monotonic()
        self._play_preview_from(sec, start_timer=True)

    def _on_play_preview(self) -> None:
        if self._is_playing:
            self._on_stop()
            return
        start_s, _end_s = self._waveform.trim_range()
        self._play_preview_from(start_s, start_timer=True)

    def _on_send_to_mic(self) -> None:
        def send(wav: Path) -> None:
            mon, mon_vol, mic_vol = self._get_volumes()
            mode = t("trim.status_sending") if self._injector.apo_installed else t("trim.status_speaker_mode")
            self._play_seq += 1
            seq = self._play_seq
            self._is_playing = True
            self._is_preview_playing = False
            self._sync_play_button()
            self._status_lbl.setText(mode)
            self._start_playhead(wav)
            self._injector.play_wav(
                wav,
                volume=mon_vol,
                mic_volume=mic_vol,
                send_to_mic=True,
                monitor_enabled=mon,
                on_done=lambda s=seq: self.playback_done.emit(s),
            )

        self._ensure_rendered(send)

    def _on_stop(self) -> None:
        self._play_seq += 1
        self._pending_then = None
        self._pending_key = None
        self._queued_then = None
        self._is_playing = False
        self._is_preview_playing = False
        self._scrub_was_playing = False
        self._injector.stop()
        self._stop_playhead()
        self._sync_play_button()
        self._status_lbl.setText(t("common.stopped"))

    def _on_reset_original(self) -> None:
        self._on_stop()
        self._waveform.set_range(0.0, self._duration_s)
        s, e = self._waveform.trim_range()
        self._on_range_changed(s, e)
        self.reload_effects(select_id="normal")
        self._cache_key = None
        self._rendered_wav = None
        self._rendered_dur_s = None

    def _on_save(self) -> None:
        name = self._name_edit.text().strip() or t("trim.untitled_clip")
        start_s, end_s = self._waveform.trim_range()

        def save_rendered(wav: Path) -> None:
            clips_root = paths.clips_dir()
            clip_id = self._existing.id if self._existing else uuid.uuid4().hex[:8]
            safe_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in name).strip("_") or "clip"
            dest = clips_root / f"{safe_slug[:28]}_{clip_id}.wav"
            shutil.copy2(wav, dest)
            if self._existing:
                old_path = resolve_clip_path(self._existing.file)
                if old_path != dest and old_path.is_file():
                    try:
                        old_path.unlink()
                    except OSError:
                        pass

            dur = probe_wav_duration(dest)
            fx_name = self._current_effect()["name"]
            if self._has_raw_source:
                preset_label = fx_name
            else:
                preset_label = (
                    self._existing.preset
                    if self._existing and self._current_effect_id == "normal"
                    else fx_name
                )
            sel_keys = (
                list(self._selected_keys)
                if self._selected_keys
                else (list(self._existing.selected_keys) if self._existing else [])
            )
            entry = ClipEntry(
                id=clip_id,
                name=name,
                file=str(dest.relative_to(paths.user_data_dir())),
                hotkey=self._hotkey_btn.hotkey(),
                preset=preset_label,
                duration=round(dur, 2),
                source_dir=self._existing.source_dir if self._existing else "",
                selected_keys=sel_keys,
                trim_start=round(start_s, 3),
                trim_end=round(end_s, 3),
                effect_id=self._current_effect_id,
            )
            self.clip_saved.emit(entry)
            self.accept()

        self._ensure_rendered(save_rendered)

    def _cleanup_temp_previews(self) -> None:
        for p in self._created_temps:
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        self._created_temps.clear()
        self._rendered_wav = None

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not getattr(self, "_dark_titlebar_applied", False):
            self._dark_titlebar_applied = True
            apply_dark_titlebar(self)

    def _release_waveform_cache(self) -> None:
        if hasattr(self, "_waveform") and self._waveform is not None:
            self._waveform.release_cache()
        QPixmapCache.clear()
        gc.collect()

    def closeEvent(self, event) -> None:
        self._stop_playhead()
        self._injector.stop()
        if self._worker_thread and self._worker_thread.isRunning():
            self._worker_thread.quit()
            self._worker_thread.wait(1000)
        self._cleanup_temp_previews()
        self._release_waveform_cache()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._stop_playhead()
        self._injector.stop()
        self._cleanup_temp_previews()
        self._release_waveform_cache()
        super().done(result)


class _DecodeWorker(QObject):
    """Background FFmpeg decoder for drag-and-drop / browsed audio files."""

    finished = Signal(str, str, str)  # (wav_path, display_name, error)

    def __init__(self, src_path: Path, dst_wav: Path) -> None:
        super().__init__()
        self.src_path = src_path
        self.dst_wav = dst_wav

    def run(self) -> None:
        try:
            out = decode_audio_to_wav(self.src_path, self.dst_wav)
            self.finished.emit(str(out), self.src_path.name, "")
        except Exception as exc:
            self.finished.emit("", self.src_path.name, str(exc))


def _first_supported_media_url(mime_data) -> Optional[str]:
    """Return the first local file path in mime_data with a supported audio or video extension."""
    if not mime_data or not mime_data.hasUrls():
        return None
    for url in mime_data.urls():
        if url.isLocalFile():
            local_path = url.toLocalFile()
            if Path(local_path).suffix.lower() in SUPPORTED_MEDIA_EXTS:
                return local_path
    return None


class _ExportWorker(QThread):
    """Background FFmpeg WAV-to-MP3 exporter."""

    export_finished = Signal(str, str)  # (dst_mp3_path, error_message)

    def __init__(
        self,
        src_wav: Path,
        dst_mp3: Path,
        title: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.src_wav = Path(src_wav)
        self.dst_mp3 = Path(dst_mp3)
        self.title = title

    def run(self) -> None:
        try:
            out_path = export_wav_to_mp3(self.src_wav, self.dst_mp3, title=self.title)
            self.export_finished.emit(out_path, "")
        except Exception as exc:
            self.export_finished.emit(str(self.dst_mp3), str(exc))


class _ApoProcessWorker(QThread):
    """Waits on the elevated APO setup process handle and reads its log on exit."""

    finished_apo = Signal(int, str)  # (exit_code, log_text)

    def __init__(self, h_process: int, log_path: Path, parent=None) -> None:
        super().__init__(parent)
        self._h_process = int(h_process)
        self._log_path = Path(log_path)

    def run(self) -> None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
        kernel32.WaitForSingleObject.restype = wt.DWORD
        kernel32.GetExitCodeProcess.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
        kernel32.GetExitCodeProcess.restype = wt.BOOL
        kernel32.CloseHandle.argtypes = [wt.HANDLE]
        kernel32.CloseHandle.restype = wt.BOOL

        exit_code = -1
        handle = wt.HANDLE(self._h_process)
        try:
            if kernel32.WaitForSingleObject(handle, 60000) == 0:
                code = wt.DWORD()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    exit_code = int(code.value)
        finally:
            kernel32.CloseHandle(handle)

        log_text = ""
        if self._log_path.is_file():
            try:
                log_text = self._log_path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                pass
        self.finished_apo.emit(exit_code, log_text)


class _LevelMeterWidget(QWidget):
    """Crisp 12-segment OLED input level bar for the transport telemetry strip."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(82, 12)
        self._active = False
        self._lit = 0

    def set_level(self, active: bool, lit_segments: int = 0) -> None:
        lit = max(0, min(12, int(lit_segments)))
        if self._active != bool(active) or self._lit != lit:
            self._active = bool(active)
            self._lit = lit
            self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        seg_w, seg_h, gap = 5, 10, 2
        y = (self.height() - seg_h) // 2
        for i in range(12):
            x = i * (seg_w + gap)
            if self._active and i < self._lit:
                color = QColor("#ff6229") if i >= 10 else QColor("#65d692")
            elif not self._active and i == 0:
                color = QColor("#2a4735")
            else:
                color = QColor("#1f2428")
            p.fillRect(x, y, seg_w, seg_h, color)


class _OledTelemetryStrip(QFrame):
    """Recessed OLED telemetry strip showing IN-LVL meter and BUF/sample-rate readout."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("OledStrip")
        self.setFixedHeight(26)
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 10, 0)
        lay.setSpacing(8)

        in_lbl = QLabel("IN-LVL")
        in_lbl.setStyleSheet(
            f"color: #848a94; font-family: {_MONO_FONT}; font-size: 10px; font-weight: 700; letter-spacing: 0.6px;"
        )
        self._meter = _LevelMeterWidget()
        self._readout = QLabel("BUF:30.0s • 48kHz")
        self._readout.setStyleSheet(
            f"color: #65d692; font-family: {_MONO_FONT}; font-size: 11px; font-weight: 600;"
        )

        lay.addWidget(in_lbl)
        lay.addWidget(self._meter)
        lay.addStretch()
        lay.addWidget(self._readout)

    def update_telemetry(self, buffer_seconds: int, sample_rate: int, active: bool) -> None:
        khz = sample_rate / 1000.0 if sample_rate > 0 else 48.0
        khz_txt = f"{khz:.0f}kHz" if abs(khz - round(khz)) < 0.05 else f"{khz:.1f}kHz"
        self._readout.setText(f"BUF:{float(buffer_seconds):.1f}s • {khz_txt}")
        self._meter.set_level(active, 7 if active else 0)


class _AudioDropZone(QFrame):
    """Perforated hardware dot-matrix drag-and-drop & click-to-browse media import bar."""

    file_dropped = Signal(str)
    browse_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setFixedHeight(38)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("dragOver", False)
        self._custom_status = False

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 2, 12, 2)
        lay.setSpacing(8)
        lay.addStretch()
        self._icon_lbl = QLabel()
        self._icon_lbl.setPixmap(_svg_icon("upload", "#848a94", 14).pixmap(QSize(14, 14)))
        self._label = QLabel(t("main.drop_default"))
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setStyleSheet("color: #b4b9c2; font-size: 12px; font-weight: 500;")
        lay.addWidget(self._icon_lbl)
        lay.addWidget(self._label)
        lay.addStretch()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 15))
        w, h = self.width(), self.height()
        for y in range(6, h - 4, 8):
            for x in range(6, w - 4, 8):
                p.drawRect(x, y, 1, 1)

    def retranslate_ui(self) -> None:
        if not self._custom_status:
            if self.property("dragOver"):
                self._label.setText(t("main.drop_hover"))
            else:
                self._label.setText(t("main.drop_default"))

    def set_drag_over(self, active: bool) -> None:
        val = bool(active)
        if self.property("dragOver") != val:
            self.setProperty("dragOver", val)
            self.style().unpolish(self)
            self.style().polish(self)
            if val:
                self._icon_lbl.setPixmap(_svg_icon("upload", "#ff6229", 14).pixmap(QSize(14, 14)))
                self._label.setText(t("main.drop_hover"))
                self._label.setStyleSheet("color: #ff8659; font-size: 12px; font-weight: 600;")
            elif not self._custom_status:
                self._icon_lbl.setPixmap(_svg_icon("upload", "#848a94", 14).pixmap(QSize(14, 14)))
                self._label.setText(t("main.drop_default"))
                self._label.setStyleSheet("color: #b4b9c2; font-size: 12px; font-weight: 500;")

    def set_status_text(self, text: Optional[str]) -> None:
        if text:
            self._custom_status = True
            self._icon_lbl.setPixmap(_svg_icon("upload", "#ff6229", 14).pixmap(QSize(14, 14)))
            self._label.setText(text)
            self._label.setStyleSheet("color: #f2f3f5; font-size: 12px; font-weight: 600;")
        else:
            self._custom_status = False
            self._icon_lbl.setPixmap(_svg_icon("upload", "#848a94", 14).pixmap(QSize(14, 14)))
            self._label.setText(t("main.drop_default"))
            self._label.setStyleSheet("color: #b4b9c2; font-size: 12px; font-weight: 500;")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.browse_clicked.emit()
            return
        super().mousePressEvent(event)

    def dragEnterEvent(self, event) -> None:
        if _first_supported_media_url(event.mimeData()) is not None:
            self.set_drag_over(True)
            event.acceptProposedAction()
            return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.set_drag_over(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self.set_drag_over(False)
        media_path = _first_supported_media_url(event.mimeData())
        if media_path is not None:
            event.acceptProposedAction()
            self.file_dropped.emit(media_path)
            return
        event.ignore()


class _DeviceScanWorker(QObject):
    """Background audio device enumerator so MainWindow opens instantly."""

    finished = Signal(object, object)  # (mics: list[dict], loopbacks: list[str])

    def __init__(self, include_loopbacks: bool = True) -> None:
        super().__init__()
        self._include_loopbacks = bool(include_loopbacks)

    def run(self) -> None:
        try:
            mics = list_microphones()
        except Exception:
            mics = []
        loopbacks: list[str] = []
        if self._include_loopbacks:
            try:
                loopbacks = list_loopback_devices()
            except Exception:
                loopbacks = []
        self.finished.emit(mics, loopbacks)


_ORPHANED_THREADS: set[tuple[QThread, Optional[QObject]]] = set()


def _detach_running_thread(
    thread: Optional[QThread],
    worker: Optional[QObject],
    *,
    wait_ms: int = 500,
    signals: tuple = (),
) -> None:
    """Stop a QThread safely without ever destroying a running C++ QThread."""
    for sig in signals:
        try:
            sig.disconnect()
        except Exception:
            pass
    if thread is None:
        return
    if thread.isRunning():
        thread.quit()
        if not thread.wait(wait_ms):
            entry = (thread, worker)
            _ORPHANED_THREADS.add(entry)
            thread.setParent(None)

            def _reap(ent=entry) -> None:
                _ORPHANED_THREADS.discard(ent)
                if ent[1] is not None:
                    ent[1].deleteLater()
                ent[0].deleteLater()

            thread.finished.connect(_reap)
            return
    if worker is not None:
        worker.deleteLater()
    thread.deleteLater()


def _format_bytes_mb(num_bytes: int) -> str:
    mb = max(0.0, float(num_bytes) / (1024.0 * 1024.0))
    return f"{mb:.1f} MB"


class _UpdateCheckWorker(QObject):
    """Background worker that checks GitHub Releases without blocking the UI thread."""

    finished = Signal(object)  # updater.UpdateCheckResult

    def __init__(self, timeout: float = 10.0) -> None:
        super().__init__()
        self._timeout = float(timeout)

    def run(self) -> None:
        try:
            result = updater.check_for_updates(timeout=self._timeout)
        except Exception as exc:
            result = updater.UpdateCheckResult(
                status="error",
                current_version=paths.APP_VERSION,
                error=str(exc),
                error_code="unknown",
            )
        self.finished.emit(result)


class _UpdateDownloadWorker(QObject):
    """Background worker that downloads and SHA-256 verifies a release installer."""

    progress = Signal(int, int)  # downloaded_bytes, total_bytes
    verifying = Signal()
    finished = Signal(str, str, bool)  # installer_path_str, error_msg, cancelled

    def __init__(self, release: updater.ReleaseInfo, dest_dir: Path) -> None:
        super().__init__()
        self._release = release
        self._dest_dir = Path(dest_dir)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        last_emit = [0.0]

        def _on_progress(downloaded: int, total: int) -> None:
            now = time.monotonic()
            if downloaded == 0 or (total > 0 and downloaded >= total) or (now - last_emit[0]) >= 0.06:
                last_emit[0] = now
                self.progress.emit(int(downloaded), int(total))

        try:
            exe_path = updater.download_and_verify_update(
                self._release,
                self._dest_dir,
                on_progress=_on_progress,
                cancel_event=self._cancel_event,
                on_verifying=self.verifying.emit,
            )
            self.finished.emit(str(exe_path), "", False)
        except updater.UpdateCancelledError:
            self.finished.emit("", "", True)
        except Exception as exc:
            self.finished.emit("", str(exc), False)


class UpdateDialog(QDialog):
    """Dark-themed update review, download progress, and SHA-256 verification dialog."""

    def __init__(
        self,
        release: updater.ReleaseInfo,
        *,
        is_frozen_build: bool,
        confirm_before_download: Optional[Callable[[], bool]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._release = release
        self._is_frozen = bool(is_frozen_build)
        self._confirm_before_download = confirm_before_download
        self._dl_thread: Optional[QThread] = None
        self._dl_worker: Optional[_UpdateDownloadWorker] = None
        self._downloading: bool = False
        self._closing: bool = False
        self.verified_installer_path: Optional[Path] = None

        self.setWindowTitle(t("update.window_title"))
        self.setWindowIcon(make_app_icon())
        self.setModal(True)
        self.resize(500, 400)
        self.setMinimumWidth(440)
        self.setStyleSheet(DARK_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QLabel(t("update.header_available"))
        hdr.setAlignment(_text_align())
        hdr.setStyleSheet("font-size: 16px; font-weight: 800; color: #f2f3f5;")
        root.addWidget(hdr)

        meta_card = QFrame()
        meta_card.setObjectName("Card")
        meta_lay = QVBoxLayout(meta_card)
        meta_lay.setContentsMargins(12, 8, 12, 8)
        meta_lay.setSpacing(4)

        ver_lbl = QLabel(
            t(
                "update.version_change",
                current=ltr(f"v{paths.APP_VERSION}"),
                new=ltr(f"v{release.version}"),
            )
        )
        ver_lbl.setAlignment(_text_align())
        ver_lbl.setStyleSheet(f"color: #65d692; font-family: {_MONO_FONT}; font-size: 12px; font-weight: 700;")
        meta_lay.addWidget(ver_lbl)

        if release.installer_size > 0:
            size_lbl = QLabel(t("update.file_size", size=ltr(_format_bytes_mb(release.installer_size))))
            size_lbl.setAlignment(_text_align())
            size_lbl.setStyleSheet(f"color: #b4b9c2; font-family: {_MONO_FONT}; font-size: 11px;")
            meta_lay.addWidget(size_lbl)
        root.addWidget(meta_card)

        if not self._is_frozen:
            dev_card = QFrame()
            dev_card.setStyleSheet(
                "QFrame { background-color: #2b2112; border: 1px solid #6b4c1a; border-radius: 6px; }"
            )
            dev_lay = QHBoxLayout(dev_card)
            dev_lay.setContentsMargins(10, 8, 10, 8)
            dev_lbl = QLabel(t("update.dev_mode_notice"))
            dev_lbl.setWordWrap(True)
            dev_lbl.setAlignment(_text_align())
            dev_lbl.setStyleSheet("color: #fbbf24; font-size: 12px; background: transparent; border: none;")
            dev_lay.addWidget(dev_lbl)
            root.addWidget(dev_card)

        notes_hdr = QLabel(t("update.notes_label"))
        notes_hdr.setAlignment(_text_align())
        notes_hdr.setStyleSheet("color: #b4b9c2; font-size: 12px; font-weight: 700;")
        root.addWidget(notes_hdr)

        self._notes_edit = QPlainTextEdit()
        self._notes_edit.setReadOnly(True)
        self._notes_edit.setPlainText(release.notes or t("update.notes_empty"))
        self._notes_edit.setMinimumHeight(130)
        root.addWidget(self._notes_edit, 1)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(False)
        root.addWidget(self._progress_bar)

        self._status_lbl = QLabel("")
        self._status_lbl.setAlignment(_text_align())
        self._status_lbl.setStyleSheet(f"color: #b4b9c2; font-family: {_MONO_FONT}; font-size: 11px;")
        self._status_lbl.setVisible(False)
        root.addWidget(self._status_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self._github_btn = QPushButton(t("update.btn_open_github"))
        self._github_btn.clicked.connect(self._on_open_github)
        btn_row.addWidget(self._github_btn)

        btn_row.addStretch()

        self._later_btn = QPushButton(t("update.btn_later"))
        self._later_btn.clicked.connect(self._on_later_or_cancel)
        btn_row.addWidget(self._later_btn)

        self._update_btn = QPushButton(t("update.btn_update_now"))
        self._update_btn.setObjectName("Primary")
        self._update_btn.setIcon(_svg_icon("download", "#121212", 14))
        self._update_btn.setIconSize(QSize(14, 14))
        self._update_btn.clicked.connect(self._on_update_now)
        self._update_btn.setEnabled(self._is_frozen)
        btn_row.addWidget(self._update_btn)

        root.addLayout(btn_row)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not getattr(self, "_dark_titlebar_applied", False):
            self._dark_titlebar_applied = True
            apply_dark_titlebar(self)

    def _on_open_github(self) -> None:
        url = self._release.html_url
        if updater.is_trusted_release_page_url(url):
            qurl = QUrl(url, QUrl.ParsingMode.StrictMode)
            if qurl.isValid():
                QDesktopServices.openUrl(qurl)

    def _on_update_now(self) -> None:
        if self._downloading or not self._is_frozen:
            return
        if self._confirm_before_download is not None and not self._confirm_before_download():
            return
        self._downloading = True
        self._update_btn.setEnabled(False)
        self._later_btn.setText(t("common.cancel"))
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(True)
        self._status_lbl.setText(
            t(
                "update.status_downloading",
                done=ltr("0.0 MB"),
                total=ltr(_format_bytes_mb(self._release.installer_size)),
            )
            if self._release.installer_size > 0
            else t("update.status_downloading_unknown", done=ltr("0.0 MB"))
        )
        self._status_lbl.setVisible(True)

        thread = QThread(self)
        worker = _UpdateDownloadWorker(self._release, paths.updates_dir())
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_download_progress, Qt.ConnectionType.QueuedConnection)
        worker.verifying.connect(self._on_download_verifying, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(self._on_download_finished, Qt.ConnectionType.QueuedConnection)
        self._dl_thread = thread
        self._dl_worker = worker
        thread.start()

    @Slot(int, int)
    def _on_download_progress(self, downloaded: int, total: int) -> None:
        if not self._downloading:
            return
        if total > 0:
            pct = min(100, int((downloaded * 100) // total))
            if self._progress_bar.maximum() == 0:
                self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(pct)
            self._status_lbl.setText(
                t(
                    "update.status_downloading",
                    done=ltr(_format_bytes_mb(downloaded)),
                    total=ltr(_format_bytes_mb(total)),
                )
            )
        else:
            if self._progress_bar.maximum() != 0:
                self._progress_bar.setRange(0, 0)
            self._status_lbl.setText(
                t("update.status_downloading_unknown", done=ltr(_format_bytes_mb(downloaded)))
            )

    @Slot()
    def _on_download_verifying(self) -> None:
        if not self._downloading:
            return
        self._status_lbl.setText(t("update.status_verifying"))

    def _cleanup_download_thread(self, wait_ms: int = 1500) -> None:
        thread = self._dl_thread
        worker = self._dl_worker
        self._dl_thread = None
        self._dl_worker = None
        sigs = (
            tuple(
                s
                for s in (
                    getattr(worker, "progress", None),
                    getattr(worker, "verifying", None),
                    getattr(worker, "finished", None),
                )
                if s is not None
            )
            if worker is not None
            else ()
        )
        _detach_running_thread(thread, worker, wait_ms=wait_ms, signals=sigs)

    @Slot(str, str, bool)
    def _on_download_finished(self, installer_str: str, err: str, cancelled: bool) -> None:
        self._cleanup_download_thread()
        self._downloading = False
        self._later_btn.setText(t("update.btn_later"))
        self._later_btn.setEnabled(True)

        if self._closing:
            return

        if cancelled:
            self._progress_bar.setVisible(False)
            self._status_lbl.setText(t("update.status_cancelled"))
            self._update_btn.setEnabled(self._is_frozen)
            return

        if err or not installer_str:
            self._progress_bar.setVisible(False)
            self._status_lbl.setVisible(False)
            self._update_btn.setEnabled(self._is_frozen)
            QMessageBox.warning(
                self,
                t("update.download_failed_title"),
                t("update.download_failed_body", err=err or "Unknown error"),
            )
            return

        self.verified_installer_path = Path(installer_str)
        self._status_lbl.setText(t("update.status_launching"))
        self.accept()

    def cancel_active_download(self) -> None:
        self._closing = True
        if self._dl_worker is not None:
            self._dl_worker.cancel()
        self._cleanup_download_thread(wait_ms=1000)
        self._downloading = False

    def _on_later_or_cancel(self) -> None:
        if self._downloading and self._dl_worker is not None:
            self._later_btn.setEnabled(False)
            self._dl_worker.cancel()
            return
        self.reject()

    def reject(self) -> None:
        if self._downloading and self._dl_worker is not None:
            self._closing = True
            self._later_btn.setEnabled(False)
            self._dl_worker.cancel()
            self._cleanup_download_thread(wait_ms=1000)
            self._downloading = False
        super().reject()

    def closeEvent(self, event) -> None:
        if self._downloading and self._dl_worker is not None:
            self._closing = True
            self._later_btn.setEnabled(False)
            self._dl_worker.cancel()
            self._cleanup_download_thread(wait_ms=1000)
            self._downloading = False
        super().closeEvent(event)


class MainWindow(QMainWindow):
    """Minimal dark soundboard & capture controller."""

    capture_requested = Signal()
    fast_clip_requested = Signal()
    play_clip_requested = Signal(str)
    stop_audio_requested = Signal()
    clip_playback_done = Signal(int)
    loopback_status_changed = Signal(str, str)
    render_device_changed = Signal()
    buffer_duration_changed = Signal(int)
    language_changed = Signal(str)
    live_voice_toggle_requested = Signal()

    _BUFFER_PRESETS: tuple[int, ...] = (10, 15, 30, 60, 120)
    _MIN_WIDTH: int = 720
    _MIN_HEIGHT_COLLAPSED: int = 500
    _MIN_HEIGHT_EXPANDED: int = 710

    def __init__(
        self,
        ring_buffer,
        injector: MicInjector,
        config: dict,
        clips: list[ClipEntry],
        on_save_state: Callable[[dict, list[ClipEntry]], list[str]],
        on_update_exit: Optional[Callable[[Path], None]] = None,
        bg_controller: Optional[BackgroundAudioController] = None,
    ) -> None:
        super().__init__()
        self._ring = ring_buffer
        self._injector = injector
        self._config = config
        self._config["buffer_seconds"] = clamp_buffer_seconds(
            self._config.get("buffer_seconds", DEFAULT_BUFFER_SECONDS)
        )
        self._config["fast_clip_seconds"] = clamp_fast_clip_seconds(
            self._config.get("fast_clip_seconds", DEFAULT_FAST_CLIP_SECONDS)
        )
        self._config["bg_mute_percent"] = clamp_bg_mute_percent(
            self._config.get("bg_mute_percent", 0)
        )
        self._bg_controller = bg_controller or BackgroundAudioController(
            level_percent=self._config["bg_mute_percent"],
            recovery_path=paths.bg_mute_recovery_path(),
        )
        self._bg_mute_bridge = BgMuteBridge(
            self._bg_controller,
            on_percent_changed=self._on_bg_mute_percent_changed,
            parent=self,
        )
        self._clips = clips
        self._on_save_state = on_save_state
        self._on_update_exit = on_update_exit
        self._update_check_thread: Optional[QThread] = None
        self._update_check_worker: Optional[_UpdateCheckWorker] = None
        self._update_check_silent: bool = False
        self._available_update: Optional[updater.ReleaseInfo] = None
        self._update_dialog: Optional[UpdateDialog] = None
        self._active_popup: Optional[TrimDialog] = None
        self._active_picker: Optional[ChannelPickerDialog] = None
        self._active_snapshot: Optional[CaptureSnapshot] = None
        self._active_selected_keys: list[str] = []
        self._active_capture_wav: Optional[Path] = None
        self._editing_clip: Optional[ClipEntry] = None
        self._transitioning_session: bool = False
        self._fast_clip_busy: bool = False
        self._fast_clip_thread: Optional[QThread] = None
        self._fast_clip_worker: Optional[_FastClipWorker] = None
        self._toast_label: Optional[QLabel] = None
        self._tmp_capture_dir = paths.temp_dir()
        self._scan_thread: Optional[QThread] = None
        self._scan_worker: Optional[_DeviceScanWorker] = None
        self._decode_thread: Optional[QThread] = None
        self._decode_worker: Optional[_DecodeWorker] = None
        self._pending_import_wav: Optional[Path] = None
        self._last_export_dir: Optional[Path] = None
        self._export_workers: list[_ExportWorker] = []
        self._apo_worker: Optional[_ApoProcessWorker] = None
        self._devices_scanned: bool = False
        self._default_mic_name: Optional[str] = None
        self._clip_play_seq: int = 0
        self._playing_clip_id: Optional[str] = None
        self._playing_clip_mode: Optional[str] = None  # "mic" or "preview"
        self._clip_row_buttons: dict[str, tuple[QPushButton, QPushButton, QPushButton]] = {}
        self._status_override_until: float = 0.0
        self._status_restore_timer = QTimer(self)
        self._status_restore_timer.setSingleShot(True)
        self._status_restore_timer.timeout.connect(self._on_status_override_expired)
        self._tray_trim_timer = QTimer(self)
        self._tray_trim_timer.setSingleShot(True)
        self._tray_trim_timer.setInterval(250)
        self._tray_trim_timer.timeout.connect(self._on_tray_trim_timeout)

        self.setWindowTitle(t("app.title"))
        self.setWindowIcon(make_app_icon())
        self.resize(780, 740)
        self.setMinimumSize(self._MIN_WIDTH, self._MIN_HEIGHT_EXPANDED)
        self.setAcceptDrops(True)
        _install_app_style()
        self.setStyleSheet(DARK_QSS)

        central = QWidget()
        self.setCentralWidget(central)
        central_v = QVBoxLayout(central)
        central_v.setContentsMargins(0, 0, 0, 0)
        central_v.setSpacing(0)

        body_host = QWidget()
        outer = QHBoxLayout(body_host)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._content_container = QWidget()
        self._content_container.setMaximumWidth(920)
        self._content_container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        outer.addStretch(0)
        outer.addWidget(self._content_container, 1)
        outer.addStretch(0)
        central_v.addWidget(body_host, 1)

        root = QVBoxLayout(self._content_container)
        root.setContentsMargins(18, 14, 18, 10)
        root.setSpacing(10)

        # Header & Live Status Badge
        top = QHBoxLayout()
        top.setSpacing(8)
        brand_logo = QLabel()
        brand_logo.setPixmap(make_app_logo_pixmap(18, max(2.0, self.devicePixelRatioF())))
        brand_logo.setStyleSheet("background: transparent; border: none;")
        brand = QLabel(t("app.title"))
        brand.setStyleSheet("font-size: 20px; font-weight: 800; color: #f2f3f5; letter-spacing: -0.3px;")

        self._status_badge = QFrame()
        self._status_badge.setObjectName("StatusBadge")
        badge_lay = QHBoxLayout(self._status_badge)
        badge_lay.setContentsMargins(8, 4, 10, 4)
        badge_lay.setSpacing(6)
        self._status_dot = QFrame()
        self._status_dot.setFixedSize(7, 7)
        self._status_dot.setStyleSheet("background-color: #65d692; border-radius: 2px; border: none;")
        self._status_pill = QLabel()
        self._status_pill.setStyleSheet("color: #65d692; font-size: 11px; font-weight: 600;")
        badge_lay.addWidget(self._status_dot)
        badge_lay.addWidget(self._status_pill)

        top.addWidget(brand_logo)
        top.addWidget(brand)
        top.addSpacing(4)
        top.addWidget(self._status_badge)

        # Compact "AI Live" pill: only visible while live AI voice is running.
        self._ai_live_active: bool = False
        self._ai_live_label: str = ""
        self._ai_live_pill = QPushButton()
        self._ai_live_pill.setObjectName("Accent")
        self._ai_live_pill.setMinimumHeight(26)
        self._ai_live_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ai_live_pill.setToolTip(t("ai.pill_tooltip"))
        self._ai_live_pill.setVisible(False)
        self._ai_live_pill.clicked.connect(lambda: self._switch_view(1))
        top.addWidget(self._ai_live_pill)

        top.addStretch()

        self._bg_mute_ctrl = BgMuteControl(self._bg_mute_bridge, self)
        top.addWidget(self._bg_mute_ctrl)

        self._effects_btn = QPushButton(t("main.effects_btn"))
        self._effects_btn.setIcon(_svg_icon("sliders", "#f2f3f5", 14))
        self._effects_btn.setIconSize(QSize(14, 14))
        self._effects_btn.setToolTip(t("main.effects_tooltip"))
        self._effects_btn.clicked.connect(self._open_manage_effects)
        top.addWidget(self._effects_btn)

        self._lang_btn = QPushButton(t("lang.toggle_btn"))
        self._lang_btn.setMinimumWidth(52)
        self._lang_btn.setToolTip(t("lang.tooltip"))
        self._lang_btn.clicked.connect(self._on_toggle_language)
        top.addWidget(self._lang_btn)
        root.addLayout(top)

        # Segmented primary view switcher (Soundboard <-> Live AI Voice)
        view_bar = QHBoxLayout()
        view_bar.setContentsMargins(0, 0, 0, 0)
        view_bar.setSpacing(8)
        self._tab_seg = QFrame()
        self._tab_seg.setObjectName("SegmentedControl")
        tab_lay = QHBoxLayout(self._tab_seg)
        tab_lay.setContentsMargins(3, 3, 3, 3)
        tab_lay.setSpacing(2)
        self._tab_soundboard_btn = QPushButton(t("ai.tab_soundboard"))
        self._tab_voice_ai_btn = QPushButton(t("ai.tab_voice_ai"))
        for idx, tab_btn in enumerate((self._tab_soundboard_btn, self._tab_voice_ai_btn)):
            tab_btn.setObjectName("BufPresetBtn")
            tab_btn.setCheckable(True)
            tab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            tab_btn.setMinimumHeight(28)
            tab_btn.setIconSize(QSize(12, 12))
            tab_btn.clicked.connect(lambda _=False, i=idx: self._switch_view(i))
            tab_lay.addWidget(tab_btn)
        self._tab_soundboard_btn.setChecked(True)
        view_bar.addWidget(self._tab_seg)
        view_bar.addStretch()
        root.addLayout(view_bar)

        # Page 0 = soundboard/capture/settings/clips, Page 1 = Live AI Voice
        self._view_stack = QStackedWidget()
        self._view_stack.setObjectName("ViewStack")
        page0 = QWidget()
        page0_lay = QVBoxLayout(page0)
        page0_lay.setContentsMargins(0, 0, 0, 0)
        page0_lay.setSpacing(10)
        self._view_stack.addWidget(page0)
        root.addWidget(self._view_stack, 1)

        # Impossible-to-miss banner when active headset does not have Pre-Mix Clean Voice enabled
        self._render_apo_banner = QFrame()
        self._render_apo_banner.setObjectName("RenderApoBanner")
        self._render_apo_banner.setStyleSheet(
            "QFrame#RenderApoBanner { background-color: #2b2112; border: 1px solid #6b4c1a; border-radius: 7px; }"
        )
        rb_lay = QHBoxLayout(self._render_apo_banner)
        rb_lay.setContentsMargins(12, 7, 10, 7)
        rb_lay.setSpacing(10)
        self._render_banner_dot = QFrame()
        self._render_banner_dot.setFixedSize(8, 8)
        self._render_banner_dot.setStyleSheet("background-color: #fbbf24; border-radius: 4px; border: none;")
        self._render_banner_lbl = QLabel()
        self._render_banner_lbl.setWordWrap(True)
        self._render_banner_lbl.setStyleSheet("color: #fde68a; font-size: 12px; font-weight: 600; background: transparent;")
        self._render_banner_btn = QPushButton(t("main.render_banner_enable_btn"))
        self._render_banner_btn.setObjectName("Primary")
        self._render_banner_btn.setMinimumHeight(28)
        self._render_banner_btn.clicked.connect(self._on_render_banner_action)
        rb_lay.addWidget(self._render_banner_dot)
        rb_lay.addWidget(self._render_banner_lbl, 1)
        rb_lay.addWidget(self._render_banner_btn)
        self._render_apo_banner.setVisible(False)
        self._render_banner_mode: str = "enable"  # "enable" | "sound_settings"
        page0_lay.addWidget(self._render_apo_banner)

        # Instant Capture, Global Stop Bar & OLED Telemetry Strip
        cap_card = QFrame()
        cap_card.setObjectName("Card")
        cap_outer = QVBoxLayout(cap_card)
        cap_outer.setContentsMargins(12, 10, 12, 10)
        cap_outer.setSpacing(8)

        cap_lay = QHBoxLayout()
        cap_lay.setSpacing(8)

        cap_hk = str(self._config.get("capture_hotkey", "F9") or "F9")
        buf_s = self._buffer_seconds()
        self._capture_btn = QPushButton()
        self._capture_btn.setObjectName("Primary")
        self._capture_btn.setIcon(_svg_icon("scissors", "#121212", 15))
        self._capture_btn.setIconSize(QSize(15, 15))
        self._capture_btn.setMinimumHeight(38)
        self._capture_btn.clicked.connect(self.capture_last_30s)

        self._cap_hotkey_btn = HotkeyCaptureButton(cap_hk, allow_empty=False)
        self._cap_hotkey_btn.setMinimumHeight(34)
        self._cap_hotkey_btn.hotkey_changed.connect(self._on_capture_hotkey_changed)

        stop_hk = str(self._config.get("stop_hotkey", "F10") or "")
        self._stop_btn = QPushButton()
        self._stop_btn.setObjectName("StopIdle")
        self._stop_btn.setIcon(_svg_icon("stop", "#848a94", 13))
        self._stop_btn.setIconSize(QSize(13, 13))
        self._stop_btn.setEnabled(False)
        self._stop_btn.setMinimumHeight(38)
        self._stop_btn.clicked.connect(self.stop_all_audio)

        self._stop_hotkey_btn = HotkeyCaptureButton(stop_hk, allow_empty=True)
        self._stop_hotkey_btn.setMinimumHeight(34)
        self._stop_hotkey_btn.hotkey_changed.connect(self._on_stop_hotkey_changed)

        self._clip_hk_lbl = QLabel(t("main.clip_hk_label"))
        self._clip_hk_lbl.setStyleSheet("color: #848a94; font-size: 12px; font-weight: 600;")
        self._stop_hk_lbl = QLabel(t("main.stop_hk_label"))
        self._stop_hk_lbl.setStyleSheet("color: #848a94; font-size: 12px; font-weight: 600;")
        cap_lay.addWidget(self._capture_btn, 1)
        cap_lay.addWidget(self._clip_hk_lbl)
        cap_lay.addWidget(self._cap_hotkey_btn)
        cap_lay.addSpacing(4)
        cap_lay.addWidget(self._stop_btn)
        cap_lay.addWidget(self._stop_hk_lbl)
        cap_lay.addWidget(self._stop_hotkey_btn)
        cap_outer.addLayout(cap_lay)

        fast_lay = QHBoxLayout()
        fast_lay.setSpacing(6)
        fast_hk = str(self._config.get("fast_clip_hotkey", "F8") or "")
        fast_secs = self._fast_clip_seconds()

        self._fast_clip_btn = QPushButton()
        self._fast_clip_btn.setIcon(_svg_icon("play", "#f2f3f5", 12))
        self._fast_clip_btn.setIconSize(QSize(12, 12))
        self._fast_clip_btn.setMinimumHeight(30)
        self._fast_clip_btn.clicked.connect(self.fast_clip_capture)

        self._fast_hk_lbl = QLabel(t("main.fast_clip_hk_label"))
        self._fast_hk_lbl.setStyleSheet("color: #848a94; font-size: 11px; font-weight: 600;")
        self._fast_hotkey_btn = HotkeyCaptureButton(fast_hk, allow_empty=True)
        self._fast_hotkey_btn.setMinimumHeight(28)
        self._fast_hotkey_btn.hotkey_changed.connect(self._on_fast_clip_hotkey_changed)

        self._fast_sec_lbl = QLabel(t("main.fast_clip_sec_label"))
        self._fast_sec_lbl.setStyleSheet("color: #848a94; font-size: 11px; font-weight: 600;")
        self._fast_sec_spin = QSpinBox()
        self._fast_sec_spin.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus)
        self._fast_sec_spin.setRange(MIN_FAST_CLIP_SECONDS, MAX_FAST_CLIP_SECONDS)
        self._fast_sec_spin.setValue(fast_secs)
        self._fast_sec_spin.setSuffix(t("main.buffer_spin_suffix"))
        self._fast_sec_spin.setFixedWidth(74)
        self._fast_sec_spin.setMinimumHeight(28)
        self._fast_sec_spin.setKeyboardTracking(False)
        self._fast_sec_spin.valueChanged.connect(self._on_fast_clip_seconds_changed)

        self._fast_fx_lbl = QLabel(t("main.fast_clip_fx_label"))
        self._fast_fx_lbl.setStyleSheet("color: #848a94; font-size: 11px; font-weight: 600;")
        self._fast_fx_combo = QComboBox()
        self._fast_fx_combo.setMinimumHeight(28)
        self._fast_fx_combo.setMinimumWidth(120)
        self._reload_fast_clip_effects()
        self._fast_fx_combo.currentIndexChanged.connect(self._on_fast_clip_effect_changed)

        fast_lay.addWidget(self._fast_clip_btn, 1)
        fast_lay.addWidget(self._fast_hk_lbl)
        fast_lay.addWidget(self._fast_hotkey_btn)
        fast_lay.addWidget(self._fast_sec_lbl)
        fast_lay.addWidget(self._fast_sec_spin)
        fast_lay.addWidget(self._fast_fx_lbl)
        fast_lay.addWidget(self._fast_fx_combo)
        cap_outer.addLayout(fast_lay)

        self._telemetry_strip = _OledTelemetryStrip()
        self._telemetry_strip.update_telemetry(
            buf_s, int(getattr(self._ring, "sample_rate", 48000)), False
        )
        cap_outer.addWidget(self._telemetry_strip)
        page0_lay.addWidget(cap_card)

        # Collapsible Audio & Capture Settings Toggle Bar
        toggle_row = QHBoxLayout()
        toggle_row.setContentsMargins(0, 0, 0, 0)
        self._setup_toggle_btn = QPushButton(t("main.setup_toggle_expanded"))
        self._setup_toggle_btn.setObjectName("SectionToggle")
        self._setup_toggle_btn.setIcon(_svg_icon("chevron_down", "#848a94", 13))
        self._setup_toggle_btn.setIconSize(QSize(13, 13))
        self._setup_toggle_btn.setCheckable(True)
        self._setup_toggle_btn.setChecked(True)
        self._setup_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._setup_toggle_btn.setToolTip(t("main.setup_toggle_tooltip"))
        self._setup_toggle_btn.toggled.connect(self._on_setup_section_toggled)
        toggle_row.addWidget(self._setup_toggle_btn)
        toggle_row.addStretch()
        page0_lay.addLayout(toggle_row)

        self._setup_section = QWidget()
        self._setup_section.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        setup_lay = QVBoxLayout(self._setup_section)
        setup_lay.setContentsMargins(0, 0, 0, 0)
        setup_lay.setSpacing(10)

        # Microphone, Direct Mic APO & Dual Hardware Fader Mixer
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_outer = QVBoxLayout(ctrl_card)
        ctrl_outer.setContentsMargins(12, 10, 12, 10)
        ctrl_outer.setSpacing(10)

        mic_row = QHBoxLayout()
        mic_row.setSpacing(8)
        self._mic_combo = QComboBox()
        self._mic_combo.setMinimumWidth(180)
        self._mic_combo.view().setMinimumWidth(340)
        self._mic_combo.setToolTip(t("main.mic_combo_tooltip"))
        self._mic_guids: dict[Optional[str], Optional[str]] = {None: None}
        saved_mic = self._config.get("mic_device")
        self._mic_combo.addItem(t("main.mic_default_scanning"), None)
        if saved_mic:
            self._mic_combo.addItem(str(saved_mic), saved_mic)
            self._mic_combo.setCurrentIndex(1)
        self._mic_combo.currentIndexChanged.connect(self._on_settings_changed)

        self._refresh_dev_btn = QPushButton("")
        self._refresh_dev_btn.setIcon(_svg_icon("refresh", "#f2f3f5", 14))
        self._refresh_dev_btn.setIconSize(QSize(14, 14))
        self._refresh_dev_btn.setToolTip(t("main.refresh_devices_tooltip"))
        self._refresh_dev_btn.setFixedWidth(36)
        self._refresh_dev_btn.clicked.connect(self._start_device_scan)

        self._apo_btn = QPushButton(t("main.enable_direct_mic"))
        self._apo_btn.setToolTip(t("main.enable_direct_mic_tooltip"))
        self._apo_btn.clicked.connect(self._on_toggle_apo)

        self._mic_lbl = QLabel(t("main.mic_label"))
        self._mic_lbl.setStyleSheet("color: #b4b9c2; font-weight: 600;")
        mic_row.addWidget(self._mic_lbl)
        mic_row.addWidget(self._mic_combo, 1)
        mic_row.addWidget(self._refresh_dev_btn)
        mic_row.addWidget(self._apo_btn)
        ctrl_outer.addLayout(mic_row)

        mic_divider = QFrame()
        mic_divider.setObjectName("Divider")
        ctrl_outer.addWidget(mic_divider)

        mix_grid = QGridLayout()
        mix_grid.setContentsMargins(0, 0, 0, 0)
        mix_grid.setHorizontalSpacing(18)
        mix_grid.setVerticalSpacing(4)
        mix_grid.setColumnStretch(0, 1)
        mix_grid.setColumnStretch(1, 1)

        mic_vol_pct = int(round(float(self._config.get("mic_volume", 1.0)) * 100))
        self._mic_vol_slider = QSlider(Qt.Orientation.Horizontal)
        self._mic_vol_slider.setRange(0, 150)
        self._mic_vol_slider.setValue(mic_vol_pct)
        self._mic_vol_slider.setMinimumWidth(80)
        self._mic_vol_slider.setToolTip(t("main.mic_vol_tooltip"))
        self._mic_vol_slider.valueChanged.connect(self._on_settings_changed)

        self._mic_vol_lbl = QLabel(ltr(f"{mic_vol_pct}%"))
        self._mic_vol_lbl.setStyleSheet(
            f"color: #b4b9c2; font-family: {_MONO_FONT}; font-size: 11px; font-weight: 600;"
        )
        self._mic_vol_lbl.setToolTip(self._mic_vol_slider.toolTip())

        self._mic_vol_title_lbl = QLabel(t("main.mic_vol_label"))
        self._mic_vol_title_lbl.setStyleSheet("color: #b4b9c2; font-size: 12px; font-weight: 600;")

        mic_fader_hdr = QHBoxLayout()
        mic_fader_hdr.setContentsMargins(0, 0, 0, 0)
        mic_fader_hdr.addWidget(self._mic_vol_title_lbl)
        mic_fader_hdr.addStretch()
        mic_fader_hdr.addWidget(self._mic_vol_lbl)

        self._monitor_chk = QCheckBox(t("main.monitor_chk"))
        self._monitor_chk.setToolTip(t("main.monitor_chk_tooltip"))
        self._monitor_chk.setChecked(bool(self._config.get("monitor_enabled", True)))
        self._monitor_chk.toggled.connect(self._on_settings_changed)

        vol_pct = int(round(float(self._config.get("monitor_volume", 0.85)) * 100))
        self._vol_slider = QSlider(Qt.Orientation.Horizontal)
        self._vol_slider.setRange(0, 150)
        self._vol_slider.setValue(vol_pct)
        self._vol_slider.setMinimumWidth(80)
        self._vol_slider.setEnabled(self._monitor_chk.isChecked())
        self._vol_slider.setToolTip(t("main.monitor_vol_tooltip"))
        self._vol_slider.valueChanged.connect(self._on_settings_changed)

        self._vol_lbl = QLabel(ltr(f"{vol_pct}%"))
        self._vol_lbl.setStyleSheet(
            f"color: #b4b9c2; font-family: {_MONO_FONT}; font-size: 11px; font-weight: 600;"
        )
        self._vol_lbl.setToolTip(self._vol_slider.toolTip())

        mon_fader_hdr = QHBoxLayout()
        mon_fader_hdr.setContentsMargins(0, 0, 0, 0)
        mon_fader_hdr.addWidget(self._monitor_chk)
        mon_fader_hdr.addStretch()
        mon_fader_hdr.addWidget(self._vol_lbl)

        mix_grid.addLayout(mic_fader_hdr, 0, 0)
        mix_grid.addWidget(self._mic_vol_slider, 1, 0)
        mix_grid.addLayout(mon_fader_hdr, 0, 1)
        mix_grid.addWidget(self._vol_slider, 1, 1)
        ctrl_outer.addLayout(mix_grid)
        setup_lay.addWidget(ctrl_card)

        # Listening Source & Buffer Duration
        listen_card = QFrame()
        listen_card.setObjectName("Card")
        listen_outer = QVBoxLayout(listen_card)
        listen_outer.setContentsMargins(12, 10, 12, 10)
        listen_outer.setSpacing(8)

        listen_row = QHBoxLayout()
        listen_row.setSpacing(8)
        self._loopback_combo = QComboBox()
        self._loopback_combo.view().setMinimumWidth(340)
        self._loopback_combo.setToolTip(t("main.loopback_tooltip"))
        self._loopback_combo.addItem(t("main.loopback_default"), None)
        saved_lb = self._config.get("loopback_device")
        if saved_lb:
            self._loopback_combo.addItem(str(saved_lb).replace(" [Loopback]", ""), saved_lb)
            self._loopback_combo.setCurrentIndex(1)
        self._loopback_combo.currentIndexChanged.connect(self._on_loopback_changed)

        self._capture_lbl = QLabel(t("main.capture_label"))
        self._capture_lbl.setStyleSheet("color: #b4b9c2; font-weight: 600;")
        listen_row.addWidget(self._capture_lbl)
        listen_row.addWidget(self._loopback_combo, 1)
        listen_outer.addLayout(listen_row)

        self._clean_voice_chk = QCheckBox(t("main.clean_game_voice_chk"))
        self._clean_voice_chk.setChecked(bool(self._config.get("clean_game_voice", True)))
        self._clean_voice_chk.setToolTip(t("main.clean_game_voice_tooltip"))
        self._clean_voice_chk.toggled.connect(self._on_clean_game_voice_changed)
        listen_outer.addWidget(self._clean_voice_chk)

        # Rolling buffer duration selector (recessed segmented control + compact stepper)
        buf_row = QHBoxLayout()
        buf_row.setSpacing(8)
        self._buf_lbl = QLabel(t("main.buffer_label"))
        self._buf_lbl.setStyleSheet("color: #b4b9c2; font-size: 13px; font-weight: 600;")
        buf_row.addWidget(self._buf_lbl)

        seg_frame = QFrame()
        seg_frame.setObjectName("SegmentedControl")
        seg_lay = QHBoxLayout(seg_frame)
        seg_lay.setContentsMargins(3, 3, 3, 3)
        seg_lay.setSpacing(2)

        self._buf_preset_btns: dict[int, QPushButton] = {}
        for sec in self._BUFFER_PRESETS:
            pbtn = QPushButton(t("main.buffer_preset", n=sec))
            pbtn.setObjectName("BufPresetBtn")
            pbtn.setCheckable(True)
            pbtn.setChecked(sec == buf_s)
            pbtn.setToolTip(t("main.buffer_preset_tooltip", n=sec))
            pbtn.clicked.connect(lambda _=False, s=sec: self._on_buffer_seconds_changed(s))
            self._buf_preset_btns[sec] = pbtn
            seg_lay.addWidget(pbtn)
        buf_row.addWidget(seg_frame)

        self._buf_spin = QSpinBox()
        self._buf_spin.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus)
        self._buf_spin.setRange(MIN_BUFFER_SECONDS, MAX_BUFFER_SECONDS)
        self._buf_spin.setValue(buf_s)
        self._buf_spin.setSuffix(t("main.buffer_spin_suffix"))
        self._buf_spin.setFixedWidth(84)
        self._buf_spin.setMinimumHeight(30)
        self._buf_spin.setKeyboardTracking(False)
        self._buf_spin.setToolTip(t("main.buffer_spin_tooltip", min=MIN_BUFFER_SECONDS, max=MAX_BUFFER_SECONDS))
        self._buf_spin.valueChanged.connect(self._on_buffer_seconds_changed)
        buf_row.addWidget(self._buf_spin)
        buf_row.addStretch()
        listen_outer.addLayout(buf_row)

        # Recessed OLED listening readout box
        self._listen_oled = QFrame()
        self._listen_oled.setObjectName("OledReadout")
        oled_lay = QHBoxLayout(self._listen_oled)
        oled_lay.setContentsMargins(10, 6, 10, 6)
        oled_lay.setSpacing(8)
        self._listen_dot = QFrame()
        self._listen_dot.setFixedSize(6, 6)
        self._listen_dot.setStyleSheet("background-color: #65d692; border-radius: 2px; border: none;")
        self._listening_label = QLabel(t("main.listening_checking"))
        self._listening_label.setAlignment(_text_align())
        self._listening_label.setStyleSheet(
            f"color: #65d692; font-family: {_MONO_FONT}; font-size: 11px; font-weight: 500;"
        )
        oled_lay.addWidget(self._listen_dot)
        oled_lay.addWidget(self._listening_label, 1)
        listen_outer.addWidget(self._listen_oled)

        setup_lay.addWidget(listen_card)
        page0_lay.addWidget(self._setup_section)

        # Compact Drag-and-Drop Audio/Video File Import Zone
        self._drop_zone = _AudioDropZone()
        self._drop_zone.setToolTip(t("main.drop_tooltip"))
        self._drop_zone.file_dropped.connect(self.import_audio_file)
        self._drop_zone.browse_clicked.connect(self._browse_import_audio)
        page0_lay.addWidget(self._drop_zone)

        # Saved Clips Header
        list_hdr = QHBoxLayout()
        self._saved_clips_lbl = QLabel(t("main.saved_clips_header"))
        self._saved_clips_lbl.setAlignment(_text_align())
        self._saved_clips_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #f2f3f5; letter-spacing: 0.3px;")
        self._count_lbl = QLabel()
        self._count_lbl.setStyleSheet(f"color: #848a94; font-family: {_MONO_FONT}; font-size: 11px;")
        list_hdr.addWidget(self._saved_clips_lbl)
        list_hdr.addStretch()
        list_hdr.addWidget(self._count_lbl)
        page0_lay.addLayout(list_hdr)

        # Saved Clips Scroll List
        self._scroll = QScrollArea()
        self._scroll.setMinimumHeight(130)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list_host = QWidget()
        self._list_layout = QVBoxLayout(self._list_host)
        self._list_layout.setContentsMargins(0, 0, 4, 0)
        self._list_layout.setSpacing(8)
        self._list_layout.addStretch()
        self._scroll.setWidget(self._list_host)
        page0_lay.addWidget(self._scroll, 1)

        # Page 1: Live AI Voice Changer (dual-mode RVC / voice clone)
        self._voice_changer = VoiceChangerWidget(
            self._injector,
            self._config,
            clips_provider=lambda: list(self._clips),
            on_config_changed=self._on_ai_config_changed,
            on_request_apo_update=self._on_request_apo_update_from_ai,
            on_clip_cloned=self._on_ai_clip_cloned,
        )
        self._voice_changer.live_state_changed.connect(self._on_ai_live_state_changed)
        self._voice_changer.hotkey_changed.connect(lambda _hk: self._persist_and_bind())
        self._voice_changer.status_toast.connect(self._show_status_toast)
        self._view_stack.addWidget(self._voice_changer)
        self.live_voice_toggle_requested.connect(self._voice_changer.toggle_live_voice)
        self._switch_view(0)

        # Hardware Footer Strip (#202226 with 1px #191b1e top border)
        footer_strip = QFrame()
        footer_strip.setObjectName("FooterStrip")
        footer_outer = QHBoxLayout(footer_strip)
        footer_outer.setContentsMargins(0, 0, 0, 0)
        footer_outer.setSpacing(0)

        footer_inner_w = QWidget()
        footer_inner_w.setStyleSheet("background: transparent;")
        footer_inner_w.setMaximumWidth(920)
        footer_inner_w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        footer_v = QVBoxLayout(footer_inner_w)
        footer_v.setContentsMargins(18, 8, 18, 8)
        footer_v.setSpacing(5)

        footer_row = QHBoxLayout()
        footer_row.setSpacing(16)
        self._startup_chk = QCheckBox(t("main.startup_chk"))
        self._startup_chk.setToolTip(t("main.startup_tooltip"))
        self._startup_chk.setChecked(paths.is_startup_enabled())
        self._startup_chk.toggled.connect(self._on_startup_toggled)

        self._tray_close_chk = QCheckBox(t("main.tray_close_chk"))
        self._tray_close_chk.setToolTip(t("main.tray_close_tooltip"))
        self._tray_close_chk.setChecked(bool(self._config.get("minimize_to_tray", True)))
        self._tray_close_chk.toggled.connect(self._on_tray_close_toggled)

        footer_row.addWidget(self._startup_chk)
        footer_row.addWidget(self._tray_close_chk)
        footer_row.addStretch()

        self._version_lbl = QLabel(ltr(t("main.version_label", ver=paths.APP_VERSION)))
        self._version_lbl.setStyleSheet(f"color: #848a94; font-family: {_MONO_FONT}; font-size: 11px;")
        footer_row.addWidget(self._version_lbl)

        self._update_btn = QPushButton(t("main.check_updates_btn"))
        self._update_btn.setObjectName("ExportCard")
        self._update_btn.setIcon(_svg_icon("refresh", "#b4b9c2", 12))
        self._update_btn.setIconSize(QSize(12, 12))
        self._update_btn.setToolTip(t("main.check_updates_tooltip"))
        self._update_btn.clicked.connect(self._on_update_button_clicked)
        footer_row.addWidget(self._update_btn)
        footer_v.addLayout(footer_row)

        self._status_bar_lbl = QLabel("")
        self._status_bar_lbl.setAlignment(_text_align())
        self._status_bar_lbl.setStyleSheet(f"color: #848a94; font-family: {_MONO_FONT}; font-size: 11px;")
        footer_v.addWidget(self._status_bar_lbl)

        footer_outer.addStretch(0)
        footer_outer.addWidget(footer_inner_w, 1)
        footer_outer.addStretch(0)
        central_v.addWidget(footer_strip)

        self.capture_requested.connect(self.capture_last_30s)
        self.fast_clip_requested.connect(self.fast_clip_capture)
        self.play_clip_requested.connect(self.play_clip_by_id)
        self.stop_audio_requested.connect(self.stop_all_audio)
        self.clip_playback_done.connect(self._on_clip_playback_done)
        self.loopback_status_changed.connect(self._on_loopback_status_changed)
        self.render_device_changed.connect(self._refresh_status)
        if hasattr(self._ring, "set_render_device_changed_callback"):
            self._ring.set_render_device_changed_callback(
                lambda: self.render_device_changed.emit()
            )
        self.retranslate_ui()
        self._apply_min_window_size(self._setup_toggle_btn.isChecked())

        self._session_timer = QTimer(self)
        self._session_timer.setInterval(1500)
        self._session_timer.timeout.connect(self._refresh_listening)
        QTimer.singleShot(0, self._start_device_scan)

        self._startup_update_timer = QTimer(self)
        self._startup_update_timer.setSingleShot(True)
        self._startup_update_timer.setInterval(4000)
        self._startup_update_timer.timeout.connect(self._on_startup_update_timer)
        if paths.is_frozen():
            self._startup_update_timer.start()

    # ------------------------------------------------------------------
    # view switcher & Live AI Voice integration
    # ------------------------------------------------------------------
    def _switch_view(self, index: int) -> None:
        """Switch between the Soundboard (0) and Live AI Voice (1) pages."""
        stack = getattr(self, "_view_stack", None)
        if stack is None:
            return
        page = 1 if int(index) >= 1 else 0
        stack.setCurrentIndex(page)
        self._tab_soundboard_btn.setChecked(page == 0)
        self._tab_voice_ai_btn.setChecked(page == 1)
        if page == 1 and getattr(self, "_voice_changer", None) is not None:
            self._voice_changer.refresh_clips()

    def _on_ai_live_state_changed(self, active: bool, voice_label: str) -> None:
        """Mirror Live AI Voice state into the header pill and the AI tab icon."""
        self._ai_live_active = bool(active)
        self._ai_live_label = str(voice_label or "")
        if self._ai_live_active:
            voice = self._ai_live_label or t("ai.voice_none")
            self._ai_live_pill.setText(t("ai.pill_active", voice=ltr(voice)))
        self._ai_live_pill.setToolTip(t("ai.pill_tooltip"))
        self._ai_live_pill.setVisible(self._ai_live_active)
        self._tab_voice_ai_btn.setIcon(
            live_dot_icon("#65d692") if self._ai_live_active else QIcon()
        )

    def _on_ai_config_changed(self) -> None:
        """Persist AI voice settings edited on the Live AI Voice page."""
        self._on_save_state(self._config, self._clips)

    def _on_request_apo_update_from_ai(self) -> None:
        """Install/refresh the Direct-Mic APO dry tap requested from the AI page."""
        if self._apo_worker is not None and self._apo_worker.isRunning():
            return
        st = self._injector.refresh_apo_status()
        if not st.get("dll_built"):
            QMessageBox.warning(
                self, t("main.err_apo_missing_title"), t("main.err_apo_missing_body")
            )
            return
        guid = self._current_mic_guid()
        if not guid:
            QMessageBox.warning(self, t("main.err_no_mic_title"), t("main.err_no_mic_body"))
            return
        self._start_apo_action("install", guid, "main.enabling", "main.apo_status_enabling")

    def _on_ai_clip_cloned(self, wav_path: Path, display_name: str) -> None:
        """Adopt an offline AI-converted clip into the soundboard library."""
        src = Path(wav_path)
        if not src.is_file():
            raise FileNotFoundError(t("ai.err_clip_missing"))
        clip_id = uuid.uuid4().hex[:12]
        dest = paths.clips_dir() / f"ai_{clip_id}.wav"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        try:
            duration = float(probe_wav_duration(dest) or 0.0)
        except Exception:
            duration = 0.0
        entry = ClipEntry(
            id=clip_id,
            name=str(display_name or t("ai.cloned_default_name")),
            file=str(dest.relative_to(paths.user_data_dir())),
            hotkey="",
            preset=t("ai.cloned_preset"),
            duration=round(duration, 2),
            source_dir="",
            selected_keys=[],
            trim_start=0.0,
            trim_end=round(duration, 3),
            effect_id="normal",
        )
        self._register_clip(entry)
        self._voice_changer.refresh_clips()
        self._show_status_toast(t("ai.toast_clip_added", name=entry.name))

    def _on_toggle_language(self) -> None:
        new_lang = "ar" if get_lang() == "en" else "en"
        set_lang(new_lang)
        self._config["language"] = new_lang
        save_config(self._config)
        direction = Qt.LayoutDirection.RightToLeft if is_rtl() else Qt.LayoutDirection.LeftToRight
        app = QApplication.instance()
        if app is not None:
            app.setLayoutDirection(direction)
        self.setLayoutDirection(direction)
        self.retranslate_ui()
        self.language_changed.emit(new_lang)

    def _update_setup_toggle_icon(self) -> None:
        expanded = self._setup_toggle_btn.isChecked()
        icon_name = "chevron_down" if expanded else ("chevron_left" if is_rtl() else "chevron_right")
        self._setup_toggle_btn.setIcon(_svg_icon(icon_name, "#848a94", 13))

    def _apply_min_window_size(self, expanded: bool) -> None:
        base_h = self._MIN_HEIGHT_EXPANDED if expanded else self._MIN_HEIGHT_COLLAPSED
        if self.centralWidget() is not None and self.centralWidget().layout() is not None:
            self.centralWidget().layout().activate()
        min_h = max(base_h, self.minimumSizeHint().height())
        self.setMinimumSize(self._MIN_WIDTH, min_h)
        if self.width() < self._MIN_WIDTH or self.height() < min_h:
            self.resize(max(self.width(), self._MIN_WIDTH), max(self.height(), min_h))
            ensure_on_screen(self)

    def _on_setup_section_toggled(self, expanded: bool) -> None:
        self._setup_section.setVisible(bool(expanded))
        self._setup_toggle_btn.setText(
            t("main.setup_toggle_expanded") if expanded else t("main.setup_toggle_collapsed")
        )
        self._update_setup_toggle_icon()
        self._apply_min_window_size(bool(expanded))

    def _default_mic_item_text(self) -> str:
        if not self._devices_scanned:
            return t("main.mic_default_scanning")
        if self._default_mic_name:
            return t("main.mic_default_named", name=self._default_mic_name)
        return t("main.mic_default")

    def retranslate_ui(self) -> None:
        """Re-apply all localized labels, tooltips, and dynamic text in MainWindow live."""
        self.setWindowTitle(t("app.title"))
        self._effects_btn.setText(t("main.effects_btn"))
        self._effects_btn.setToolTip(t("main.effects_tooltip"))
        self._lang_btn.setText(t("lang.toggle_btn"))
        self._lang_btn.setToolTip(t("lang.tooltip"))

        self._tab_soundboard_btn.setText(t("ai.tab_soundboard"))
        self._tab_voice_ai_btn.setText(t("ai.tab_voice_ai"))
        self._tab_soundboard_btn.setToolTip(t("ai.tab_soundboard"))
        self._tab_voice_ai_btn.setToolTip(t("ai.tab_voice_ai"))
        self._on_ai_live_state_changed(self._ai_live_active, self._ai_live_label)

        self._clip_hk_lbl.setText(t("main.clip_hk_label"))
        self._stop_hk_lbl.setText(t("main.stop_hk_label"))
        stop_hk = str(self._config.get("stop_hotkey", "") or "").strip()
        self._stop_btn.setText(t("main.stop_btn", hk=ltr(stop_hk)) if stop_hk else t("main.stop_btn_no_hk"))
        self._stop_btn.setToolTip(t("main.stop_tooltip"))
        self._stop_hotkey_btn.setToolTip(t("main.stop_hk_tooltip"))
        self._cap_hotkey_btn.retranslate_ui()
        self._stop_hotkey_btn.retranslate_ui()
        self._fast_hk_lbl.setText(t("main.fast_clip_hk_label"))
        self._fast_hotkey_btn.retranslate_ui()
        self._fast_sec_lbl.setText(t("main.fast_clip_sec_label"))
        self._fast_sec_spin.setSuffix(t("main.buffer_spin_suffix"))
        self._fast_sec_spin.setToolTip(
            t("main.fast_clip_sec_tooltip", min=MIN_FAST_CLIP_SECONDS, max=MAX_FAST_CLIP_SECONDS)
        )
        self._fast_fx_lbl.setText(t("main.fast_clip_fx_label"))
        self._fast_fx_combo.setToolTip(t("main.fast_clip_fx_tooltip"))
        self._reload_fast_clip_effects()

        self._setup_toggle_btn.setText(
            t("main.setup_toggle_expanded")
            if self._setup_toggle_btn.isChecked()
            else t("main.setup_toggle_collapsed")
        )
        self._update_setup_toggle_icon()
        self._setup_toggle_btn.setToolTip(t("main.setup_toggle_tooltip"))

        self._mic_lbl.setText(t("main.mic_label"))
        self._mic_combo.setToolTip(t("main.mic_combo_tooltip"))
        if self._mic_combo.count() > 0:
            self._mic_combo.setItemText(0, self._default_mic_item_text())
        self._refresh_dev_btn.setToolTip(t("main.refresh_devices_tooltip"))

        self._mic_vol_title_lbl.setText(t("main.mic_vol_label"))
        self._mic_vol_slider.setToolTip(t("main.mic_vol_tooltip"))
        self._mic_vol_lbl.setText(ltr(f"{self._mic_vol_slider.value()}%"))
        self._mic_vol_lbl.setToolTip(self._mic_vol_slider.toolTip())
        self._monitor_chk.setText(t("main.monitor_chk"))
        self._monitor_chk.setToolTip(t("main.monitor_chk_tooltip"))
        self._vol_slider.setToolTip(t("main.monitor_vol_tooltip"))
        self._vol_lbl.setText(ltr(f"{self._vol_slider.value()}%"))
        self._vol_lbl.setToolTip(self._vol_slider.toolTip())

        self._capture_lbl.setText(t("main.capture_label"))
        self._loopback_combo.setToolTip(t("main.loopback_tooltip"))
        if self._loopback_combo.count() > 0:
            self._loopback_combo.setItemText(0, t("main.loopback_default"))
        self._clean_voice_chk.setText(t("main.clean_game_voice_chk"))
        self._clean_voice_chk.setToolTip(t("main.clean_game_voice_tooltip"))

        self._buf_lbl.setText(t("main.buffer_label"))
        for sec, pbtn in self._buf_preset_btns.items():
            pbtn.setText(t("main.buffer_preset", n=sec))
            pbtn.setToolTip(t("main.buffer_preset_tooltip", n=sec))
        self._buf_spin.setSuffix(t("main.buffer_spin_suffix"))
        self._buf_spin.setToolTip(t("main.buffer_spin_tooltip", min=MIN_BUFFER_SECONDS, max=MAX_BUFFER_SECONDS))

        self._drop_zone.setToolTip(t("main.drop_tooltip"))
        self._drop_zone.retranslate_ui()

        self._saved_clips_lbl.setText(t("main.saved_clips_header"))
        align = _text_align()
        self._saved_clips_lbl.setAlignment(align)
        self._listening_label.setAlignment(align)
        self._status_bar_lbl.setAlignment(align)
        self._startup_chk.setText(t("main.startup_chk"))
        self._startup_chk.setToolTip(t("main.startup_tooltip"))
        self._tray_close_chk.setText(t("main.tray_close_chk"))
        self._tray_close_chk.setToolTip(t("main.tray_close_tooltip"))
        self._version_lbl.setText(ltr(t("main.version_label", ver=paths.APP_VERSION)))
        self._sync_update_button()
        self._bg_mute_ctrl.retranslate_ui()

        self._update_duration_labels()
        self._refresh_status()
        self._rebuild_clip_list()
        changer = getattr(self, "_voice_changer", None)
        if changer is not None:
            changer.retranslate_ui()

    def _start_device_scan(self) -> None:
        if self._scan_thread is not None and self._scan_thread.isRunning():
            return
        self._refresh_dev_btn.setEnabled(False)
        thread = QThread(self)
        include_loopbacks = getattr(self._ring, "mode", "") != "procloop"
        worker = _DeviceScanWorker(include_loopbacks=include_loopbacks)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_devices_scanned, Qt.ConnectionType.QueuedConnection)
        self._scan_thread = thread
        self._scan_worker = worker
        thread.start()

    @Slot(object, object)
    def _on_devices_scanned(self, mics: list[dict], loopbacks: list[str]) -> None:
        thread = self._scan_thread
        if thread is not None:
            thread.quit()
            thread.wait(1500)
        self._scan_thread = None
        self._scan_worker = None
        self._refresh_dev_btn.setEnabled(True)

        # Populate microphones without triggering redundant restarts/saves
        selected_mic = self._config.get("mic_device")
        self._mic_combo.blockSignals(True)
        self._mic_combo.clear()
        self._mic_guids = {}
        default_mic = next((m for m in mics if m.get("is_default")), mics[0] if mics else None)
        self._devices_scanned = True
        self._default_mic_name = default_mic["name"] if default_mic else None
        self._mic_combo.addItem(self._default_mic_item_text(), None)
        self._mic_guids[None] = default_mic.get("guid") if default_mic else None
        for m in mics:
            self._mic_combo.addItem(m["name"], m["name"])
            self._mic_guids[m["name"]] = m.get("guid")
        if selected_mic:
            idx = self._mic_combo.findData(selected_mic)
            if idx >= 0:
                self._mic_combo.setCurrentIndex(idx)
        self._mic_combo.blockSignals(False)

        # Populate WASAPI loopback playback devices
        selected_lb = self._config.get("loopback_device")
        self._loopback_combo.blockSignals(True)
        self._loopback_combo.clear()
        self._loopback_combo.addItem(t("main.loopback_default"), None)
        for dev_name in loopbacks:
            clean = dev_name.replace(" [Loopback]", "")
            self._loopback_combo.addItem(clean, dev_name)
        if selected_lb:
            lidx = self._loopback_combo.findData(selected_lb)
            if lidx >= 0:
                self._loopback_combo.setCurrentIndex(lidx)
        self._loopback_combo.blockSignals(False)

        self._injector.set_target_endpoint(self._current_mic_guid())
        if hasattr(self._ring, "set_mic_device"):
            self._ring.set_mic_device(self._mic_combo.currentData())
        self._refresh_status()

    def _pause_ui_timers(self) -> None:
        if self._session_timer.isActive():
            self._session_timer.stop()

    def _resume_ui_timers(self) -> None:
        if not self.isVisible() or self.isMinimized():
            return
        self._refresh_listening()
        self._refresh_status()
        if not self._session_timer.isActive():
            self._session_timer.start()

    def _on_tray_trim_timeout(self) -> None:
        if self.isVisible() and not self.isMinimized():
            return
        if self._active_picker is not None and self._active_picker.isVisible():
            return
        if self._active_popup is not None and self._active_popup.isVisible():
            return
        QPixmapCache.clear()
        gc.collect()
        _trim_working_set()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._tray_trim_timer.stop()
        if hasattr(self._ring, "set_idle_mode"):
            self._ring.set_idle_mode(False)
        if not getattr(self, "_dark_titlebar_applied", False):
            self._dark_titlebar_applied = True
            apply_dark_titlebar(self)
        self._resume_ui_timers()

    def hideEvent(self, event) -> None:
        self.restore_bg_audio()
        self._pause_ui_timers()
        if hasattr(self._ring, "set_idle_mode"):
            self._ring.set_idle_mode(True)
        self._tray_trim_timer.start()
        super().hideEvent(event)

    def restore_bg_audio(self) -> None:
        """Restore any muted/ducked background apps back to normal."""
        if hasattr(self, "_bg_mute_bridge"):
            self._bg_mute_bridge.restore()

    def _on_bg_mute_percent_changed(self, pct: int) -> None:
        clamped = clamp_bg_mute_percent(pct)
        if self._config.get("bg_mute_percent") != clamped:
            self._config["bg_mute_percent"] = clamped
            self._on_save_state(self._config, self._clips)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            if self.isMinimized():
                self._pause_ui_timers()
                self._tray_trim_timer.start()
            elif self.isVisible():
                self._tray_trim_timer.stop()
                self._resume_ui_timers()

    def shutdown(self) -> None:
        """Stop timers, background scan/decode/update threads, and any open popups cleanly."""
        changer = getattr(self, "_voice_changer", None)
        if changer is not None:
            try:
                changer.shutdown()
            except Exception:
                pass
        self.restore_bg_audio()
        self._status_restore_timer.stop()
        self._tray_trim_timer.stop()
        self._session_timer.stop()
        self._startup_update_timer.stop()
        if self._update_dialog is not None:
            try:
                self._update_dialog.cancel_active_download()
                self._update_dialog.close()
            except Exception:
                pass
            self._update_dialog = None
        if self._update_check_thread is not None:
            upd_thread = self._update_check_thread
            upd_worker = self._update_check_worker
            self._update_check_thread = None
            self._update_check_worker = None
            sigs = (upd_worker.finished,) if upd_worker is not None else ()
            _detach_running_thread(upd_thread, upd_worker, wait_ms=400, signals=sigs)
        if self._toast_label is not None:
            try:
                self._toast_label.close()
            except Exception:
                pass
            self._toast_label = None
        self._release_capture_session()
        if self._scan_thread is not None and self._scan_thread.isRunning():
            self._scan_thread.quit()
            self._scan_thread.wait(350)
        self._scan_thread = None
        self._scan_worker = None
        if self._decode_thread is not None and self._decode_thread.isRunning():
            self._decode_thread.quit()
            self._decode_thread.wait(350)
        self._decode_thread = None
        self._decode_worker = None
        for worker in list(self._export_workers):
            if worker.isRunning():
                worker.wait(350)
        self._export_workers.clear()
        if self._apo_worker is not None and self._apo_worker.isRunning():
            self._apo_worker.wait(500)
        self._apo_worker = None
        if self._fast_clip_thread is not None and self._fast_clip_thread.isRunning():
            self._fast_clip_thread.quit()
            self._fast_clip_thread.wait(500)
        self._fast_clip_thread = None
        self._fast_clip_worker = None
        if self._pending_import_wav is not None and self._pending_import_wav.is_file():
            try:
                self._pending_import_wav.unlink()
            except OSError:
                pass
            self._pending_import_wav = None

    def _buffer_seconds(self) -> int:
        return clamp_buffer_seconds(self._config.get("buffer_seconds", DEFAULT_BUFFER_SECONDS))

    def _fast_clip_seconds(self) -> int:
        return clamp_fast_clip_seconds(self._config.get("fast_clip_seconds", DEFAULT_FAST_CLIP_SECONDS))

    def _update_duration_labels(self) -> None:
        secs = self._buffer_seconds()
        cap_hk = str(self._config.get("capture_hotkey", "F9") or "F9").strip()
        if cap_hk:
            self._capture_btn.setText(t("main.clip_last_btn", n=secs, hk=ltr(cap_hk)))
        else:
            self._capture_btn.setText(t("main.clip_last_no_hk", n=secs))
        self._capture_btn.setToolTip(t("main.clip_last_tooltip", n=secs))
        self._cap_hotkey_btn.setToolTip(t("main.clip_hk_tooltip", n=secs))

        fast_secs = self._fast_clip_seconds()
        fast_hk = str(self._config.get("fast_clip_hotkey", "") or "").strip()
        if fast_hk:
            self._fast_clip_btn.setText(t("main.fast_clip_btn", n=fast_secs, hk=ltr(fast_hk)))
        else:
            self._fast_clip_btn.setText(t("main.fast_clip_btn_no_hk", n=fast_secs))
        self._fast_clip_btn.setToolTip(t("main.fast_clip_tooltip", n=fast_secs))
        self._fast_hotkey_btn.setToolTip(t("main.fast_clip_hk_tooltip"))

        self._telemetry_strip.update_telemetry(
            secs,
            int(getattr(self._ring, "sample_rate", 48000)),
            bool(self._ring.is_running and self._ring.is_receiving_audio()),
        )
        self._refresh_listening()
        if not self._clips:
            self._rebuild_clip_list()

    def _on_buffer_seconds_changed(self, seconds: int) -> None:
        secs = clamp_buffer_seconds(seconds)
        prev = self._buffer_seconds()
        self._config["buffer_seconds"] = secs
        for preset_s, btn in self._buf_preset_btns.items():
            btn.blockSignals(True)
            btn.setChecked(preset_s == secs)
            btn.blockSignals(False)
        if self._buf_spin.value() != secs:
            self._buf_spin.blockSignals(True)
            self._buf_spin.setValue(secs)
            self._buf_spin.blockSignals(False)
        target_dur = max(secs, self._fast_clip_seconds())
        if secs != prev and hasattr(self._ring, "set_duration"):
            try:
                self._ring.set_duration(float(target_dur))
            except Exception as exc:
                self._show_status_toast(t("main.status_buffer_error", err=exc))
        self._update_duration_labels()
        self._on_save_state(self._config, self._clips)
        self.buffer_duration_changed.emit(secs)

    def _on_fast_clip_hotkey_changed(self, hk: str) -> None:
        self._config["fast_clip_hotkey"] = hk
        self._update_duration_labels()
        self._persist_and_bind()

    def _on_fast_clip_seconds_changed(self, seconds: int) -> None:
        secs = clamp_fast_clip_seconds(seconds)
        self._config["fast_clip_seconds"] = secs
        if self._fast_sec_spin.value() != secs:
            self._fast_sec_spin.blockSignals(True)
            self._fast_sec_spin.setValue(secs)
            self._fast_sec_spin.blockSignals(False)
        target_dur = max(self._buffer_seconds(), secs)
        if hasattr(self._ring, "set_duration"):
            try:
                self._ring.set_duration(float(target_dur))
            except Exception as exc:
                self._show_status_toast(t("main.status_buffer_error", err=exc))
        self._update_duration_labels()
        self._on_save_state(self._config, self._clips)

    def _reload_fast_clip_effects(self) -> None:
        effects_list = load_effects()
        target_id = str(self._config.get("fast_clip_effect", "normal") or "normal")
        fell_back = False
        if not any(fx["id"] == target_id for fx in effects_list):
            target_id = "normal"
            self._config["fast_clip_effect"] = "normal"
            fell_back = True
        self._fast_fx_combo.blockSignals(True)
        self._fast_fx_combo.clear()
        for fx in effects_list:
            self._fast_fx_combo.addItem(localize_effect_name(fx["id"], fx["name"]), fx["id"])
        idx = self._fast_fx_combo.findData(target_id)
        self._fast_fx_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._fast_fx_combo.blockSignals(False)
        if fell_back:
            self._on_save_state(self._config, self._clips)

    def _on_fast_clip_effect_changed(self, _idx: int) -> None:
        fx_id = str(self._fast_fx_combo.currentData() or "normal")
        self._config["fast_clip_effect"] = fx_id
        self._on_save_state(self._config, self._clips)

    def dragEnterEvent(self, event) -> None:
        if _first_supported_media_url(event.mimeData()) is not None:
            self._drop_zone.set_drag_over(True)
            event.acceptProposedAction()
            return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._drop_zone.set_drag_over(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self._drop_zone.set_drag_over(False)
        media_path = _first_supported_media_url(event.mimeData())
        if media_path is not None:
            event.acceptProposedAction()
            self.import_audio_file(media_path)
            return
        event.ignore()

    def _browse_import_audio(self) -> None:
        media_exts = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_MEDIA_EXTS))
        audio_exts = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_AUDIO_EXTS))
        video_exts = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_VIDEO_EXTS))
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            t("main.import_dialog_title"),
            "",
            (
                f"{t('main.import_filter_all_media', exts=media_exts)};;"
                f"{t('main.import_filter_audio', exts=audio_exts)};;"
                f"{t('main.import_filter_video', exts=video_exts)};;"
                f"{t('main.import_filter_any')}"
            ),
        )
        if chosen:
            self.import_audio_file(chosen)

    def import_audio_file(self, file_path: str | Path) -> None:
        src = Path(file_path)
        if not is_supported_audio_file(src):
            self._show_status_toast(t("main.import_unsupported"))
            return
        if self._decode_thread is not None and self._decode_thread.isRunning():
            self._show_status_toast(t("main.import_busy"))
            return

        dst_wav = self._tmp_capture_dir / f"import_{uuid.uuid4().hex[:8]}.wav"
        self._pending_import_wav = dst_wav
        status_msg = (
            t("main.import_extracting", name=src.name)
            if is_video_file(src)
            else t("main.import_decoding", name=src.name)
        )
        self._drop_zone.set_status_text(status_msg)
        self._status_bar_lbl.setText(status_msg)

        thread = QThread(self)
        worker = _DecodeWorker(src, dst_wav)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_import_decoded, Qt.ConnectionType.QueuedConnection)
        self._decode_thread = thread
        self._decode_worker = worker
        thread.start()

    @Slot(str, str, str)
    def _on_import_decoded(self, wav_str: str, src_name: str, err: str) -> None:
        thread = self._decode_thread
        if thread is not None:
            thread.quit()
            thread.wait(2000)
        self._decode_thread = None
        self._decode_worker = None
        pending = self._pending_import_wav
        self._pending_import_wav = None
        self._drop_zone.set_status_text(None)
        self._refresh_status()

        if err or not wav_str:
            if pending is not None and pending.is_file():
                try:
                    pending.unlink()
                except OSError:
                    pass
            self._show_status_toast(t("main.import_failed", err=err or t("main.import_decode_error")))
            return

        wav_path = Path(wav_str)
        self._release_capture_session()
        self._active_capture_wav = wav_path
        self._open_trim_dialog(
            wav_path,
            existing=None,
            on_change_channels=None,
            import_name=src_name,
            default_name=Path(src_name).stem,
            has_raw_source=True,
        )

    @Slot(str, str)
    def _on_loopback_status_changed(self, _state: str, _detail: str) -> None:
        self._refresh_status()
        self._refresh_listening()

    def _set_status_message(self, message: str, *, hold_ms: int = 3500, is_error: bool = False) -> None:
        """Display a transient status bar message protected from background _refresh_status() overwrites."""
        self._status_override_until = time.monotonic() + max(0.0, hold_ms / 1000.0)
        color = "#f28c8c" if is_error else "#f2f3f5"
        self._status_bar_lbl.setStyleSheet(f"color: {color}; font-family: {_MONO_FONT}; font-size: 11px;")
        self._status_bar_lbl.setText(message)
        if hold_ms > 0:
            self._status_restore_timer.start(hold_ms)
        else:
            self._status_restore_timer.stop()

    def _on_status_override_expired(self) -> None:
        if time.monotonic() < self._status_override_until - 0.01:
            return
        self._status_override_until = 0.0
        self._status_bar_lbl.setStyleSheet(f"color: #848a94; font-family: {_MONO_FONT}; font-size: 11px;")
        self._refresh_status()

    def _repolish_widget(self, w: QWidget) -> None:
        w.style().unpolish(w)
        w.style().polish(w)

    def _sync_clip_playback_buttons(self) -> None:
        """Reflect the currently active saved-clip playback state on row buttons and top Stop button."""
        active_id = self._playing_clip_id
        active_mode = self._playing_clip_mode
        for cid, (prev_btn, mic_btn, loop_btn) in list(self._clip_row_buttons.items()):
            try:
                is_prev = cid == active_id and active_mode == "preview"
                is_mic = cid == active_id and active_mode == "mic"
                is_loop = cid == active_id and active_mode == "loop"
                prev_btn.setText(t("common.stop") if is_prev else t("main.clip_preview_btn"))
                prev_btn.setIcon(_svg_icon("stop", "#f28c8c", 13) if is_prev else _svg_icon("speaker", "#f2f3f5", 13))
                prev_btn.setObjectName("Danger" if is_prev else "")
                self._repolish_widget(prev_btn)

                mic_btn.setText(t("common.stop") if is_mic else t("main.clip_play_btn"))
                mic_btn.setIcon(_svg_icon("stop", "#f28c8c", 13) if is_mic else _svg_icon("mic", "#65d692", 13))
                mic_btn.setObjectName("Danger" if is_mic else "Accent")
                self._repolish_widget(mic_btn)

                loop_btn.setText(t("common.stop") if is_loop else t("main.clip_loop_btn"))
                loop_btn.setIcon(_svg_icon("stop", "#f28c8c", 13) if is_loop else _svg_icon("loop", "#f2f3f5", 13))
                loop_btn.setObjectName("Danger" if is_loop else "")
                self._repolish_widget(loop_btn)
            except RuntimeError:
                self._clip_row_buttons.pop(cid, None)

        is_active = active_id is not None
        self._stop_btn.setEnabled(is_active)
        self._stop_btn.setObjectName("Danger" if is_active else "StopIdle")
        self._stop_btn.setIcon(_svg_icon("stop", "#f28c8c" if is_active else "#848a94", 13))
        self._repolish_widget(self._stop_btn)

    def _stop_other_dialog_playback(self) -> None:
        if self._active_picker is not None:
            try:
                self._active_picker.stop_preview()
            except Exception:
                pass
        if self._active_popup is not None:
            try:
                self._active_popup._on_stop()
            except Exception:
                pass

    def stop_all_audio(self, _checked: bool = False) -> None:
        clip_playing = self._playing_clip_id is not None
        picker_playing = bool(self._active_picker is not None and getattr(self._active_picker, "_playing_key", None))
        popup_playing = bool(
            self._active_popup is not None
            and (
                getattr(self._active_popup, "_is_playing", False)
                or getattr(self._active_popup, "_is_preview_playing", False)
                or getattr(self._active_popup, "_pending_then", None) is not None
            )
        )
        was_playing = self._injector.stop_all() or clip_playing or picker_playing or popup_playing
        self._clip_play_seq += 1
        self._playing_clip_id = None
        self._playing_clip_mode = None
        self._sync_clip_playback_buttons()
        self._stop_other_dialog_playback()
        self._set_status_message(
            t("main.status_audio_stopped") if was_playing else t("main.status_nothing_playing"),
            hold_ms=3500,
            is_error=False,
        )

    @Slot(int)
    def _on_clip_playback_done(self, seq: int) -> None:
        if seq != self._clip_play_seq:
            return
        self._playing_clip_id = None
        self._playing_clip_mode = None
        self._sync_clip_playback_buttons()
        self._status_override_until = 0.0
        self._status_restore_timer.stop()
        self._status_bar_lbl.setStyleSheet(f"color: #848a94; font-family: {_MONO_FONT}; font-size: 11px;")
        self._refresh_status()

    def _on_startup_toggled(self, checked: bool) -> None:
        try:
            paths.set_startup_enabled(bool(checked))
        except Exception as exc:
            self._startup_chk.blockSignals(True)
            self._startup_chk.setChecked(paths.is_startup_enabled())
            self._startup_chk.blockSignals(False)
            QMessageBox.warning(self, t("main.err_startup_title"), t("main.err_startup_body", err=exc))

    def _on_tray_close_toggled(self, checked: bool) -> None:
        self._config["minimize_to_tray"] = bool(checked)
        self._on_save_state(self._config, self._clips)

    def _sync_update_button(self) -> None:
        checking = self._update_check_thread is not None and self._update_check_thread.isRunning()
        if checking and not self._update_check_silent:
            self._update_btn.setEnabled(False)
            self._update_btn.setText(t("main.checking_updates_btn"))
            self._update_btn.setToolTip(t("main.check_updates_tooltip"))
            self._update_btn.setObjectName("ExportCard")
            self._update_btn.setIcon(_svg_icon("refresh", "#848a94", 12))
        elif self._available_update is not None:
            ver = self._available_update.version
            self._update_btn.setEnabled(True)
            self._update_btn.setText(t("main.update_available_btn", ver=ltr(ver)))
            self._update_btn.setToolTip(t("main.update_available_tooltip", ver=ltr(ver)))
            self._update_btn.setObjectName("Accent")
            self._update_btn.setIcon(_svg_icon("download", "#65d692", 12))
        else:
            self._update_btn.setEnabled(True)
            self._update_btn.setText(t("main.check_updates_btn"))
            self._update_btn.setToolTip(t("main.check_updates_tooltip"))
            self._update_btn.setObjectName("ExportCard")
            self._update_btn.setIcon(_svg_icon("refresh", "#b4b9c2", 12))
        self._repolish_widget(self._update_btn)

    def _on_startup_update_timer(self) -> None:
        if not paths.is_frozen():
            return
        self._start_update_check(silent=True)

    def _on_update_button_clicked(self) -> None:
        if self._available_update is not None:
            self._open_update_dialog(self._available_update)
            return
        self._start_update_check(silent=False)

    def _start_update_check(self, *, silent: bool) -> None:
        if self._update_check_thread is not None and self._update_check_thread.isRunning():
            if not silent and self._update_check_silent:
                self._update_check_silent = False
                self._sync_update_button()
            return
        self._update_check_silent = bool(silent)
        thread = QThread(self)
        worker = _UpdateCheckWorker(timeout=8.0 if silent else 10.0)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_update_check_finished, Qt.ConnectionType.QueuedConnection)
        self._update_check_thread = thread
        self._update_check_worker = worker
        self._sync_update_button()
        thread.start()

    def _format_update_check_error(self, result: updater.UpdateCheckResult) -> str:
        code = result.error_code
        if code == "no_releases":
            return t("update.err_no_releases")
        if code == "rate_limited":
            return t("update.err_rate_limited")
        if code == "network":
            return t("update.err_network")
        if code == "tls":
            return t("update.err_tls", detail=result.error)
        if code == "missing_assets":
            return t("update.err_missing_assets")
        return t("update.err_generic", detail=result.error or "Unknown error")

    @Slot(object)
    def _on_update_check_finished(self, result: updater.UpdateCheckResult) -> None:
        silent = self._update_check_silent
        thread = self._update_check_thread
        self._update_check_thread = None
        self._update_check_worker = None
        if thread is not None:
            thread.quit()
            thread.wait(1500)

        if result.status == "update_available" and result.release is not None:
            self._available_update = result.release
            self._sync_update_button()
            if not silent:
                self._open_update_dialog(result.release)
            return

        self._available_update = None
        self._sync_update_button()
        if silent:
            return

        if result.status == "up_to_date":
            self._set_status_message(
                t("update.up_to_date_body", ver=ltr(result.current_version)),
                hold_ms=4000,
                is_error=False,
            )
            QMessageBox.information(
                self,
                t("update.up_to_date_title"),
                t("update.up_to_date_body", ver=ltr(result.current_version)),
            )
            return

        QMessageBox.warning(
            self,
            t("update.check_error_title"),
            self._format_update_check_error(result),
        )

    def _is_busy_for_update(self) -> bool:
        if self._playing_clip_id is not None or self._fast_clip_busy:
            return True
        if self._active_popup is not None and self._active_popup.isVisible():
            return True
        if self._active_picker is not None and self._active_picker.isVisible():
            return True
        if self._decode_thread is not None and self._decode_thread.isRunning():
            return True
        if any(w.isRunning() for w in self._export_workers):
            return True
        if self._apo_worker is not None and self._apo_worker.isRunning():
            return True
        return False

    def _confirm_update_if_busy(self) -> bool:
        if not self._is_busy_for_update():
            return True
        ans = QMessageBox.question(
            self,
            t("update.busy_confirm_title"),
            t("update.busy_confirm_body"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return False
        self.stop_all_audio()
        return True

    def _open_update_dialog(self, release: updater.ReleaseInfo) -> None:
        if self._update_dialog is not None and self._update_dialog.isVisible():
            self._update_dialog.raise_()
            self._update_dialog.activateWindow()
            return
        dlg = UpdateDialog(
            release,
            is_frozen_build=paths.is_frozen(),
            confirm_before_download=self._confirm_update_if_busy,
            parent=self,
        )
        self._update_dialog = dlg
        verified_path: Optional[Path] = None
        accepted = False
        try:
            accepted = dlg.exec() == QDialog.DialogCode.Accepted
            verified_path = dlg.verified_installer_path
        finally:
            if self._update_dialog is dlg:
                self._update_dialog = None
            dlg.deleteLater()
        if accepted and verified_path is not None:
            self._apply_verified_update(verified_path)

    def _apply_verified_update(self, installer_path: Path) -> None:
        self.stop_all_audio()
        try:
            if self._on_update_exit is not None:
                self._on_update_exit(installer_path)
            else:
                updater.launch_installer(installer_path, silent=True)
                app = QApplication.instance()
                if app is not None:
                    app.quit()
        except Exception as exc:
            QMessageBox.warning(
                self,
                t("update.download_failed_title"),
                t("update.download_failed_body", err=str(exc)),
            )

    def _on_clean_game_voice_changed(self, checked: bool) -> None:
        self._config["clean_game_voice"] = bool(checked)
        self._on_save_state(self._config, self._clips)
        if hasattr(self._ring, "set_clean_game_voice"):
            self._ring.set_clean_game_voice(bool(checked))
        self._refresh_render_banner()

    def _on_render_banner_action(self) -> None:
        if self._render_banner_mode == "sound_settings":
            try:
                os.startfile("ms-settings:sound")
            except Exception:
                pass
            return
        self._start_apo_action("install-render", None, "main.render_enabling", "main.render_status_enabling")

    def _refresh_render_banner(self) -> None:
        """Show a clear inline banner whenever the active headset does not have Pre-Mix Clean Voice enabled."""
        if not hasattr(self, "_render_apo_banner"):
            return
        if not bool(self._config.get("clean_game_voice", True)):
            self._render_apo_banner.setVisible(False)
            return
        try:
            rst = apo_setup.get_render_status()
        except Exception:
            self._render_apo_banner.setVisible(False)
            return
        if rst.get("active") or not rst.get("dll_built") or not rst.get("target_guids"):
            self._render_apo_banner.setVisible(False)
            return
        dev_name = rst.get("active_headset_name") or t("main.loopback_default")
        if rst.get("enhancements_disabled"):
            self._render_banner_mode = "sound_settings"
            self._render_banner_lbl.setText(t("main.render_banner_enh_off", device=dev_name))
            self._render_banner_btn.setText(t("main.render_banner_sound_btn"))
        else:
            self._render_banner_mode = "enable"
            self._render_banner_lbl.setText(t("main.render_banner_missing", device=dev_name))
            self._render_banner_btn.setText(t("main.render_banner_enable_btn"))
        self._render_banner_btn.setEnabled(self._apo_worker is None or not self._apo_worker.isRunning())
        self._render_apo_banner.setVisible(True)

    def _on_loopback_changed(self) -> None:
        dev = self._loopback_combo.currentData()
        self._config["loopback_device"] = dev
        self._on_save_state(self._config, self._clips)
        try:
            self._ring.restart(dev)
        except Exception as exc:
            QMessageBox.warning(self, t("main.err_capture_title"), t("main.err_capture_body", err=exc))
        self._refresh_status()
        self._refresh_listening()

    def _apply_listening_ui(self, text: str, text_color: str, dot_color: str) -> None:
        state = (text, text_color, dot_color)
        if getattr(self, "_last_listening_ui", None) == state:
            return
        self._last_listening_ui = state
        self._listening_label.setText(text)
        self._listening_label.setStyleSheet(f"color: {text_color}; font-family: {_MONO_FONT}; font-size: 11px;")
        self._listen_dot.setStyleSheet(f"background-color: {dot_color}; border-radius: 2px; border: none;")

    def _refresh_listening(self) -> None:
        secs = self._buffer_seconds()
        sr = int(getattr(self._ring, "sample_rate", 48000))
        if self._ring.is_reconnecting:
            detail = f" ({self._ring.last_error})" if self._ring.last_error else ""
            self._apply_listening_ui(t("main.listening_reconnecting", detail=detail), "#fbbf24", "#fbbf24")
            self._telemetry_strip.update_telemetry(secs, sr, False)
            return
        if not self._ring.is_running:
            self._apply_listening_ui(t("main.listening_stopped"), "#f28c8c", "#f28c8c")
            self._telemetry_strip.update_telemetry(secs, sr, False)
            return
        apps = self._ring.refresh_active_sessions()
        raw_dev = (self._ring.device_name or "").replace(" [Loopback]", "")
        if getattr(self._ring, "mode", "") == "procloop" or raw_dev == "Per-App Capture (All Outputs)":
            dev_short = t("main.mode_per_app_outputs")
        else:
            dev_short = raw_dev or t("main.loopback_default")
        active_now = self._ring.is_receiving_audio()
        self._telemetry_strip.update_telemetry(secs, sr, active_now)
        dot_color = "#65d692" if active_now else "#2a4735"
        apps_txt = ", ".join(apps[:5]) if apps else t("main.listening_waiting")
        mic_tag = (
            t("main.mic_buf_on", n=secs)
            if getattr(self._ring, "mic_active", False)
            else t("main.mic_buf_unavailable")
        )
        mode_tag = t("main.mode_per_app_outputs") if getattr(self._ring, "mode", "") == "procloop" else dev_short
        self._apply_listening_ui(
            t("main.listening_line", dot="", apps=apps_txt, mode=mode_tag, mic=mic_tag),
            "#65d692",
            dot_color,
        )

    def _current_mic_guid(self) -> Optional[str]:
        return self._mic_guids.get(self._mic_combo.currentData())

    def _refresh_status(self) -> None:
        st = self._injector.refresh_apo_status()
        changer = getattr(self, "_voice_changer", None)
        if changer is not None:
            changer.refresh_apo_status(st)
        if self._ring.is_reconnecting:
            buf_state = t("main.buf_reconnecting")
        elif self._ring.is_running:
            buf_state = t("main.buf_per_app") if getattr(self._ring, "mode", "") == "procloop" else t("main.buf_loopback")
        else:
            buf_state = t("main.buf_off")

        enh_off = bool(st.get("enhancements_disabled"))
        if enh_off:
            self._status_pill.setText(t("main.status_pill", buf_state=buf_state, mode_state=t("main.enhancements_off")))
            self._status_badge.setToolTip(t("main.enhancements_off_tooltip"))
            self._status_badge.setStyleSheet(
                "QFrame#StatusBadge { background-color: #2b2112; border: 1px solid #6b4c1a; border-radius: 5px; }"
            )
            self._status_dot.setStyleSheet("background-color: #fbbf24; border-radius: 2px; border: none;")
            self._status_pill.setStyleSheet("color: #fbbf24; font-size: 11px; font-weight: 600;")
        else:
            apo_label = t("main.apo_active") if self._injector.apo_installed else t("main.apo_preview_mode")
            self._status_pill.setText(t("main.status_pill", buf_state=buf_state, mode_state=apo_label))
            self._status_badge.setToolTip("")
            if self._injector.apo_installed:
                self._status_badge.setStyleSheet(
                    "QFrame#StatusBadge { background-color: #121a15; border: 1px solid #2a4735; border-radius: 5px; }"
                )
                self._status_dot.setStyleSheet("background-color: #65d692; border-radius: 2px; border: none;")
                self._status_pill.setStyleSheet("color: #65d692; font-size: 11px; font-weight: 600;")
            else:
                self._status_badge.setStyleSheet(
                    "QFrame#StatusBadge { background-color: #202226; border: 1px solid #4d525c; border-radius: 5px; }"
                )
                self._status_dot.setStyleSheet("background-color: #848a94; border-radius: 2px; border: none;")
                self._status_pill.setStyleSheet("color: #b4b9c2; font-size: 11px; font-weight: 600;")

        if self._injector.apo_installed:
            self._apo_btn.setText(t("main.restore_mic"))
            self._apo_btn.setToolTip(t("main.restore_mic_tooltip"))
            self._apo_btn.setObjectName("Danger")
        elif st.get("has_backup"):
            self._apo_btn.setText(t("main.enable_direct_mic"))
            self._apo_btn.setToolTip(t("main.enable_direct_mic_backup_tooltip"))
            self._apo_btn.setObjectName("")
        else:
            self._apo_btn.setText(t("main.enable_direct_mic"))
            self._apo_btn.setToolTip(t("main.enable_direct_mic_tooltip"))
            self._apo_btn.setObjectName("")
        self._apo_btn.style().unpolish(self._apo_btn)
        self._apo_btn.style().polish(self._apo_btn)

        # Update compact live status bar at bottom
        raw_cap_dev = (self._ring.device_name or "").replace(" [Loopback]", "")
        if getattr(self._ring, "mode", "") == "procloop" or raw_cap_dev == "Per-App Capture (All Outputs)":
            cap_dev = t("main.mode_per_app_outputs")
        else:
            cap_dev = raw_cap_dev or t("main.loopback_default")
        mic_label = self._mic_combo.currentText() or t("main.mic_default")
        if len(mic_label) > 36:
            mic_label = mic_label[:35] + "…"
        mode_lbl = t("main.apo_active_short") if self._injector.apo_installed else t("main.apo_preview_short")
        if enh_off:
            mode_lbl = t("main.enhancements_off")
        if time.monotonic() >= self._status_override_until:
            self._status_bar_lbl.setStyleSheet(f"color: #848a94; font-family: {_MONO_FONT}; font-size: 11px;")
            self._status_bar_lbl.setText(t("main.status_bar", buf_state=buf_state, device=cap_dev, mic=mic_label, mode=mode_lbl))
        self._refresh_render_banner()

    def restore_all_mics_action(self) -> None:
        self._start_apo_action("restore-all", None, "main.restoring", "main.apo_status_restoring")

    def _on_toggle_apo(self) -> None:
        st = self._injector.refresh_apo_status()
        if st.get("active"):
            self._start_apo_action("uninstall", self._current_mic_guid(), "main.restoring", "main.apo_status_restoring")
            return

        if not st.get("dll_built"):
            QMessageBox.warning(
                self,
                t("main.err_apo_missing_title"),
                t("main.err_apo_missing_body"),
            )
            return
        guid = self._current_mic_guid()
        if not guid:
            QMessageBox.warning(self, t("main.err_no_mic_title"), t("main.err_no_mic_body"))
            return
        if st.get("enhancements_disabled"):
            ans = QMessageBox.warning(
                self,
                t("main.err_enhancements_title"),
                t("main.err_enhancements_body"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        self._start_apo_action("install", guid, "main.enabling", "main.apo_status_enabling")

    def _start_apo_action(
        self,
        action: str,
        guid: Optional[str],
        btn_key: str,
        status_key: str,
    ) -> None:
        if self._apo_worker is not None and self._apo_worker.isRunning():
            return
        self._apo_btn.setDisabled(True)
        self._apo_btn.setText(t(btn_key))
        self._status_bar_lbl.setText(t(status_key))
        # Release ClipMic's own memory-mapped views on ring.bin / render_ring.bin
        # so the elevated installer can resize/upgrade them without ERROR_USER_MAPPED_FILE.
        if hasattr(self._ring, "pause_rendertap"):
            self._ring.pause_rendertap()
        try:
            self._injector._ring.close()
        except Exception:
            pass
        try:
            h_process, cancelled = apo_setup.launch_elevated(action, guid)
        except OSError as exc:
            if hasattr(self._ring, "resume_rendertap"):
                self._ring.resume_rendertap()
            self._apo_btn.setDisabled(False)
            self._refresh_status()
            QMessageBox.warning(self, t("main.err_apo_setup_title"), str(exc))
            return

        if cancelled:
            if hasattr(self._ring, "resume_rendertap"):
                self._ring.resume_rendertap()
            self._apo_btn.setDisabled(False)
            self._refresh_status()
            self._status_bar_lbl.setText(t("main.apo_uac_cancelled"))
            return

        if not h_process:
            if hasattr(self._ring, "resume_rendertap"):
                self._ring.resume_rendertap()
            self._apo_btn.setDisabled(False)
            self._refresh_status()
            return

        worker = _ApoProcessWorker(h_process, apo_setup.setup_log_path(), self)
        self._apo_worker = worker
        worker.finished_apo.connect(self._on_apo_finished)
        worker.start()

    @Slot(int, str)
    def _on_apo_finished(self, exit_code: int, log_text: str) -> None:
        worker = self._apo_worker
        self._apo_worker = None
        if worker is not None:
            worker.deleteLater()
        self._apo_btn.setDisabled(False)
        if hasattr(self._ring, "resume_rendertap"):
            self._ring.resume_rendertap()
        if hasattr(self._ring, "reattach_after_audio_restart"):
            self._ring.reattach_after_audio_restart()
        if hasattr(self._ring, "restart_mic"):
            self._ring.restart_mic()
        self._start_device_scan()
        self._refresh_status()
        if log_text.startswith("ERROR:") or (exit_code != 0 and log_text):
            QMessageBox.warning(self, t("main.err_apo_setup_title"), log_text.splitlines()[0])
        elif exit_code != 0:
            QMessageBox.warning(
                self,
                t("main.err_apo_setup_title"),
                f"Elevated setup exited with code {exit_code}.",
            )

    def get_volumes(self) -> tuple[bool, float, float]:
        return (
            self._monitor_chk.isChecked(),
            self._vol_slider.value() / 100.0,
            self._mic_vol_slider.value() / 100.0,
        )

    def _on_capture_hotkey_changed(self, hk: str) -> None:
        self._config["capture_hotkey"] = hk
        self._update_duration_labels()
        self._persist_and_bind()

    def _on_stop_hotkey_changed(self, hk: str) -> None:
        self._config["stop_hotkey"] = hk
        self._stop_btn.setText(t("main.stop_btn", hk=ltr(hk)) if hk else t("main.stop_btn_no_hk"))
        self._persist_and_bind()

    def _on_settings_changed(self) -> None:
        mic_dev = self._mic_combo.currentData()
        self._config["mic_device"] = mic_dev
        self._config["monitor_enabled"] = self._monitor_chk.isChecked()
        self._vol_slider.setEnabled(self._monitor_chk.isChecked())
        self._vol_lbl.setText(ltr(f"{self._vol_slider.value()}%"))
        self._config["monitor_volume"] = round(self._vol_slider.value() / 100.0, 2)
        self._mic_vol_lbl.setText(ltr(f"{self._mic_vol_slider.value()}%"))
        self._config["mic_volume"] = round(self._mic_vol_slider.value() / 100.0, 2)
        self._injector.set_target_endpoint(self._current_mic_guid())
        if hasattr(self._ring, "set_mic_device"):
            self._ring.set_mic_device(mic_dev)
        self._refresh_status()
        self._on_save_state(self._config, self._clips)

    def _persist_and_bind(self) -> None:
        failed = self._on_save_state(self._config, self._clips)
        if failed:
            QMessageBox.warning(
                self,
                t("main.err_hotkey_title"),
                t("main.err_hotkey_body", hotkeys=ltr(", ".join(failed))),
            )

    def _show_status_toast(self, message: str, duration_ms: int = 2800) -> None:
        """Show a brief, non-intrusive status message without stealing focus or opening an empty picker."""
        self._status_bar_lbl.setText(message)
        if self._toast_label is not None:
            try:
                self._toast_label.close()
            except Exception:
                pass
            self._toast_label = None
        toast = QLabel(message)
        toast.setWindowFlags(
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        toast.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        toast.setStyleSheet(
            "background-color: #141618; color: #f2f3f5; border: 1px solid #4d525c; "
            "border-radius: 5px; padding: 10px 16px; font-size: 13px; font-weight: 600;"
        )
        toast.adjustSize()
        app = QApplication.instance()
        screen = self.screen() if self.isVisible() else (app.primaryScreen() if app else None)
        if screen is not None:
            avail = screen.availableGeometry()
            x = avail.right() - toast.width() - 24
            y = avail.bottom() - toast.height() - 28
            toast.move(max(avail.left() + 12, x), max(avail.top() + 12, y))
        toast.show()
        self._toast_label = toast

        def _hide() -> None:
            if self._toast_label is toast:
                toast.close()
                self._toast_label = None

        QTimer.singleShot(duration_ms, _hide)

    def _unlink_capture_wav(self) -> None:
        wav = self._active_capture_wav
        self._active_capture_wav = None
        if wav is not None and wav.is_file():
            try:
                wav.unlink()
            except OSError:
                pass

    def _release_capture_session(self) -> None:
        """Close active picker/trim dialogs and free frozen multi-channel snapshot RAM & temp WAV."""
        self._transitioning_session = True
        try:
            picker = self._active_picker
            self._active_picker = None
            if picker is not None:
                try:
                    picker.close()
                except Exception:
                    pass
            popup = self._active_popup
            self._active_popup = None
            if popup is not None:
                try:
                    popup.close()
                except Exception:
                    pass
        finally:
            self._transitioning_session = False

        snap = self._active_snapshot
        self._active_snapshot = None
        self._active_selected_keys = []
        self._editing_clip = None
        if snap is not None:
            snap.release()
        self._unlink_capture_wav()

    def capture_last_30s(self) -> None:
        self._release_capture_session()
        secs = self._buffer_seconds()

        if hasattr(self._ring, "snapshot_channels"):
            snap = self._ring.snapshot_channels()
            if snap.is_empty:
                snap.release()
                self._show_status_toast(t("main.status_no_audio", n=secs))
                return
            self._active_snapshot = snap
            self._active_selected_keys = snap.default_selected_keys()
            self._open_channel_picker()
            return

        # Legacy single-buffer fallback
        audio, sr = self._ring.snapshot()
        if audio.size == 0:
            self._show_status_toast(t("main.status_no_audio", n=secs))
            return
        snap_wav = self._tmp_capture_dir / f"capture_{uuid.uuid4().hex[:8]}.wav"
        write_wav(snap_wav, audio, sr)
        self._active_capture_wav = snap_wav
        self._open_trim_dialog(snap_wav, existing=None, buffer_seconds=secs, has_raw_source=True)

    def _open_channel_picker(self) -> None:
        snap = self._active_snapshot
        if snap is None or snap.is_empty:
            self._release_capture_session()
            return
        picker = ChannelPickerDialog(
            snap,
            self._injector,
            self.get_volumes,
            initial_selected=self._active_selected_keys,
            bg_mute_bridge=self._bg_mute_bridge,
            parent=self if self.isVisible() else None,
        )
        picker.channels_confirmed.connect(self._on_channels_confirmed)
        picker.finished.connect(self._on_picker_finished)
        self._active_picker = picker
        ensure_on_screen(picker)
        bring_window_to_front_once(picker)

    def _on_picker_finished(self, _res: int = 0) -> None:
        self._active_picker = None
        if not self._transitioning_session and self._active_popup is None:
            # User cancelled or closed picker directly -> free frozen snapshot
            snap = self._active_snapshot
            self._active_snapshot = None
            self._active_selected_keys = []
            self._editing_clip = None
            if not self.isVisible():
                self.restore_bg_audio()
            if snap is not None:
                snap.release()
            self._unlink_capture_wav()

    def _on_channels_confirmed(self, selected_keys: list[str]) -> None:
        snap = self._active_snapshot
        if snap is None or not selected_keys:
            return
        self._active_selected_keys = list(selected_keys)
        mixed_i16, sr = snap.mix(self._active_selected_keys)
        if mixed_i16.size == 0:
            self._show_status_toast(t("main.status_no_audio_channels"))
            return

        self._unlink_capture_wav()
        snap_wav = self._tmp_capture_dir / f"capture_{uuid.uuid4().hex[:8]}.wav"
        write_wav(snap_wav, mixed_i16, sr)
        self._active_capture_wav = snap_wav

        names = [c.name for c in snap.channels if c.key in set(self._active_selected_keys)]
        summary = " + ".join(names[:3]) + (f" +{len(names) - 3}" if len(names) > 3 else "")

        self._transitioning_session = True
        try:
            picker = self._active_picker
            self._active_picker = None
            if picker is not None:
                picker.hide()
            editing = self._editing_clip
            self._open_trim_dialog(
                snap_wav,
                existing=editing,
                on_change_channels=self._return_to_channel_picker,
                channel_summary=summary,
                channel_count=len(self._active_selected_keys),
                buffer_seconds=self._buffer_seconds(),
                initial_start=editing.trim_start if editing else None,
                initial_end=editing.trim_end if editing else None,
                initial_effect_id=editing.effect_id if editing else None,
                has_raw_source=True,
                selected_keys=self._active_selected_keys,
            )
        finally:
            self._transitioning_session = False

    def _return_to_channel_picker(self) -> None:
        if self._active_snapshot is None:
            return
        self._transitioning_session = True
        try:
            popup = self._active_popup
            self._active_popup = None
            if popup is not None:
                popup.close()
            self._open_channel_picker()
        finally:
            self._transitioning_session = False

    def _on_trim_finished(self, _res: int = 0) -> None:
        self._active_popup = None
        if not self._transitioning_session and self._active_picker is None:
            snap = self._active_snapshot
            self._active_snapshot = None
            self._active_selected_keys = []
            self._editing_clip = None
            if not self.isVisible():
                self.restore_bg_audio()
            if snap is not None:
                snap.release()
            self._unlink_capture_wav()

    def _open_manage_effects(self) -> None:
        preview_wav: Optional[Path] = None
        for clip in self._clips:
            candidate = resolve_clip_path(clip.file)
            if candidate.is_file():
                preview_wav = candidate
                break

        dlg = ManageEffectsDialog(
            self._injector,
            self.get_volumes,
            preview_wav=preview_wav,
            bg_mute_bridge=self._bg_mute_bridge,
            parent=self,
        )

        def _sync_open_trim() -> None:
            self._reload_fast_clip_effects()
            if self._active_popup is not None:
                try:
                    self._active_popup.reload_effects(select_id=dlg.last_saved_id)
                except Exception:
                    pass

        dlg.effects_changed.connect(_sync_open_trim)
        ensure_on_screen(dlg)
        dlg.exec()
        _sync_open_trim()

    def _open_trim_dialog(
        self,
        wav_path: Path,
        existing: Optional[ClipEntry],
        *,
        on_change_channels: Optional[Callable[[], None]] = None,
        channel_summary: Optional[str] = None,
        channel_count: int = 0,
        default_name: Optional[str] = None,
        buffer_seconds: Optional[int] = None,
        import_name: Optional[str] = None,
        initial_start: Optional[float] = None,
        initial_end: Optional[float] = None,
        initial_effect_id: Optional[str] = None,
        has_raw_source: bool = False,
        selected_keys: Optional[list[str]] = None,
    ) -> None:
        if self._active_popup is not None:
            self._active_popup.close()

        dlg = TrimDialog(
            wav_path,
            self._injector,
            self.get_volumes,
            existing_clip=existing,
            on_change_channels=on_change_channels,
            channel_summary=channel_summary,
            channel_count=channel_count,
            default_name=default_name,
            buffer_seconds=buffer_seconds,
            import_name=import_name,
            initial_start=initial_start,
            initial_end=initial_end,
            initial_effect_id=initial_effect_id,
            has_raw_source=has_raw_source,
            selected_keys=selected_keys,
            bg_mute_bridge=self._bg_mute_bridge,
            parent=self if self.isVisible() else None,
        )
        dlg.clip_saved.connect(self._on_clip_saved)
        dlg.finished.connect(self._on_trim_finished)
        self._active_popup = dlg
        ensure_on_screen(dlg)
        bring_window_to_front_once(dlg)

    def _register_clip(self, entry: ClipEntry) -> None:
        replaced = False
        for i, existing in enumerate(self._clips):
            if existing.id == entry.id:
                self._clips[i] = entry
                replaced = True
                break
        if not replaced:
            self._clips.insert(0, entry)
        self._rebuild_clip_list()
        self._persist_and_bind()

    def _on_clip_saved(self, entry: ClipEntry) -> None:
        if self._active_snapshot is not None:
            src_dir = paths.clip_sources_dir() / entry.id
            if (
                (src_dir / "meta.json").is_file()
                and self._editing_clip is not None
                and self._editing_clip.id == entry.id
            ):
                update_snapshot_selected_keys(src_dir, list(self._active_selected_keys))
            else:
                save_snapshot_bundle(self._active_snapshot, src_dir, list(self._active_selected_keys))
            entry.source_dir = f"clips/_sources/{entry.id}"
            entry.selected_keys = list(self._active_selected_keys)
        elif not entry.source_dir and self._editing_clip is None:
            src_wav: Optional[Path] = None
            if self._active_popup is not None and self._active_popup._source_wav.is_file():
                src_wav = self._active_popup._source_wav
            elif self._active_capture_wav is not None and self._active_capture_wav.is_file():
                src_wav = self._active_capture_wav
            if src_wav is not None:
                src_dir = paths.clip_sources_dir() / entry.id
                src_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_wav, src_dir / "original.wav")
                entry.source_dir = f"clips/_sources/{entry.id}"

        self._register_clip(entry)

    def fast_clip_capture(self) -> None:
        if self._fast_clip_busy:
            return
        self._fast_clip_busy = True
        fast_secs = self._fast_clip_seconds()

        sliced_snap: Optional[CaptureSnapshot] = None
        selected_keys: list[str] = []
        fallback_audio: Optional[np.ndarray] = None
        fallback_sr = 48000
        channel_label = "Audio"

        if hasattr(self._ring, "snapshot_channels"):
            snap = self._ring.snapshot_channels()
            if not snap.is_empty:
                sliced_snap = snap.slice_seconds(float(fast_secs))
                snap.release()
                selected_keys = sliced_snap.fast_clip_selected_keys()
                if not selected_keys and sliced_snap.channels:
                    selected_keys = [sliced_snap.channels[0].key]
                first_ch = sliced_snap.channel_by_key(selected_keys[0]) if selected_keys else None
                if first_ch is not None and first_ch.name:
                    channel_label = first_ch.name
            else:
                snap.release()

        if sliced_snap is None:
            audio, sr = self._ring.snapshot()
            if audio.size > 0 and sr > 0:
                target_frames = max(1, int(round(float(fast_secs) * float(sr))))
                fallback_audio = audio[-target_frames:].copy() if len(audio) > target_frames else audio.copy()
                fallback_sr = int(sr)

        has_snap_audio = (
            sliced_snap is not None
            and bool(selected_keys)
            and any(
                (ch := sliced_snap.channel_by_key(k)) is not None and ch.audio.size > 0
                for k in selected_keys
            )
        )
        has_fallback_audio = fallback_audio is not None and fallback_audio.size > 0
        if not has_snap_audio and not has_fallback_audio:
            if sliced_snap is not None:
                sliced_snap.release()
            self._show_status_toast(t("main.status_no_audio", n=fast_secs))
            self._fast_clip_busy = False
            return

        self._show_status_toast(t("main.fast_clip_capturing", n=fast_secs), duration_ms=2000)
        clip_id = uuid.uuid4().hex[:8]
        created_ts = time.strftime("%H:%M:%S")
        effect_id = str(self._config.get("fast_clip_effect", "normal") or "normal")

        thread = QThread(self)
        worker = _FastClipWorker(
            sliced_snap=sliced_snap,
            selected_keys=selected_keys,
            fallback_audio=fallback_audio,
            fallback_sr=fallback_sr,
            channel_label=channel_label,
            effect_id=effect_id,
            clip_id=clip_id,
            created_ts=created_ts,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_fast_clip_finished, Qt.ConnectionType.QueuedConnection)
        self._fast_clip_thread = thread
        self._fast_clip_worker = worker
        thread.start()

    @Slot(object, str)
    def _on_fast_clip_finished(self, entry: Optional[ClipEntry], err: str) -> None:
        thread = self._fast_clip_thread
        worker = self._fast_clip_worker
        self._fast_clip_thread = None
        self._fast_clip_worker = None
        if thread is not None:
            thread.quit()
            thread.wait(500)
            thread.deleteLater()
        if worker is not None:
            worker.deleteLater()
        self._fast_clip_busy = False

        if err or entry is None:
            self._show_status_toast(t("main.fast_clip_failed", err=err or "Unknown error"))
            return

        self._register_clip(entry)
        self._injector.refresh_apo_status()
        if self._injector.apo_installed and self._injector.ensure_ring_ready():
            self._start_saved_clip(entry.id, mode="mic")
        else:
            mon, _, _ = self.get_volumes()
            if mon:
                self._start_saved_clip(entry.id, mode="preview")
            self._show_status_toast(t("main.fast_clip_saved_no_mic", name=entry.name))

    def _edit_clip(self, entry: ClipEntry) -> None:
        src_dir = resolve_clip_path(entry.source_dir) if entry.source_dir else None
        if src_dir is not None and (src_dir / "meta.json").is_file():
            loaded = load_snapshot_bundle(src_dir)
            if loaded is not None:
                snap, saved_keys = loaded
                self._release_capture_session()
                self._editing_clip = entry
                self._active_snapshot = snap
                valid_keys = {c.key for c in snap.channels}
                keys = [k for k in (entry.selected_keys or saved_keys) if k in valid_keys]
                if not keys:
                    keys = snap.default_selected_keys()
                self._active_selected_keys = keys

                mixed_i16, sr = snap.mix(self._active_selected_keys)
                if mixed_i16.size > 0:
                    snap_wav = self._tmp_capture_dir / f"capture_{uuid.uuid4().hex[:8]}.wav"
                    write_wav(snap_wav, mixed_i16, sr)
                    self._active_capture_wav = snap_wav
                    names = [c.name for c in snap.channels if c.key in set(self._active_selected_keys)]
                    summary = " + ".join(names[:3]) + (f" +{len(names) - 3}" if len(names) > 3 else "")
                    self._open_trim_dialog(
                        snap_wav,
                        existing=entry,
                        on_change_channels=self._return_to_channel_picker,
                        channel_summary=summary,
                        channel_count=len(self._active_selected_keys),
                        initial_start=entry.trim_start,
                        initial_end=entry.trim_end,
                        initial_effect_id=entry.effect_id,
                        has_raw_source=True,
                        selected_keys=self._active_selected_keys,
                    )
                    return

        if src_dir is not None and (src_dir / "original.wav").is_file():
            self._release_capture_session()
            self._editing_clip = entry
            self._open_trim_dialog(
                src_dir / "original.wav",
                existing=entry,
                initial_start=entry.trim_start,
                initial_end=entry.trim_end,
                initial_effect_id=entry.effect_id,
                has_raw_source=True,
            )
            return

        wav_path = resolve_clip_path(entry.file)
        if not wav_path.is_file():
            QMessageBox.warning(self, t("main.err_missing_file_title"), t("main.err_missing_file_body", path=wav_path))
            return
        self._release_capture_session()
        self._editing_clip = entry
        self._open_trim_dialog(wav_path, existing=entry, has_raw_source=False)

    def _change_clip_source(self, entry: ClipEntry) -> None:
        src_dir = resolve_clip_path(entry.source_dir) if entry.source_dir else None
        if src_dir is None or not (src_dir / "meta.json").is_file():
            return
        loaded = load_snapshot_bundle(src_dir)
        if loaded is None:
            return
        snap, saved_keys = loaded
        self._release_capture_session()
        self._editing_clip = entry
        self._active_snapshot = snap
        valid_keys = {c.key for c in snap.channels}
        keys = [k for k in (entry.selected_keys or saved_keys) if k in valid_keys]
        if not keys:
            keys = snap.default_selected_keys()
        self._active_selected_keys = keys
        self._open_channel_picker()

    def _default_export_dir(self) -> Path:
        if self._last_export_dir is not None and self._last_export_dir.is_dir():
            return self._last_export_dir
        desktop = Path.home() / "Desktop"
        return desktop if desktop.is_dir() else Path.home()

    def _export_clip_mp3(self, entry: ClipEntry) -> None:
        src_wav = resolve_clip_path(entry.file)
        if not src_wav.is_file():
            self._show_status_toast(t("main.export_missing", name=entry.name))
            return

        default_name = f"{sanitize_filename(entry.name)}.mp3"
        initial_path = str(self._default_export_dir() / default_name)
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            t("main.export_dialog_title"),
            initial_path,
            t("main.export_filter"),
        )
        if not chosen:
            return

        dst_path = Path(chosen)
        if dst_path.suffix.lower() != ".mp3":
            dst_path = dst_path.with_name(dst_path.name + ".mp3")
        self._last_export_dir = dst_path.parent
        self._status_bar_lbl.setText(t("main.export_in_progress", name=dst_path.name))

        worker = _ExportWorker(src_wav, dst_path, title=entry.name, parent=self)
        self._export_workers.append(worker)
        worker.export_finished.connect(self._on_export_finished, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(lambda w=worker: self._cleanup_export_worker(w))
        worker.start()

    @Slot(str, str)
    def _on_export_finished(self, dst_str: str, err: str) -> None:
        if err:
            self._show_status_toast(t("main.export_failed", err=err))
            return
        fname = Path(dst_str).name if dst_str else "MP3"
        self._show_status_toast(t("main.export_done", name=fname))

    def _cleanup_export_worker(self, worker: _ExportWorker) -> None:
        try:
            self._export_workers.remove(worker)
        except ValueError:
            pass
        worker.deleteLater()

    def _show_clip_context_menu(self, card: QWidget, pos, entry: ClipEntry) -> None:
        menu = QMenu(self)
        preview_act = menu.addAction(t("main.ctx_preview"))
        play_act = menu.addAction(t("main.ctx_play"))
        edit_act = menu.addAction(t("main.ctx_edit"))
        has_bundle = bool(entry.source_dir and (resolve_clip_path(entry.source_dir) / "meta.json").is_file())
        change_src_act = menu.addAction(t("clip.change_source")) if has_bundle else None
        export_act = menu.addAction(t("main.ctx_export"))
        menu.addSeparator()
        del_act = menu.addAction(t("main.ctx_delete"))

        chosen = menu.exec(card.mapToGlobal(pos))
        if chosen is preview_act:
            self.preview_clip_by_id(entry.id)
        elif chosen is play_act:
            self.play_clip_by_id(entry.id)
        elif chosen is edit_act:
            self._edit_clip(entry)
        elif change_src_act is not None and chosen is change_src_act:
            self._change_clip_source(entry)
        elif chosen is export_act:
            self._export_clip_mp3(entry)
        elif chosen is del_act:
            self._delete_clip(entry)

    def _delete_clip(self, entry: ClipEntry) -> None:
        if self._playing_clip_id == entry.id:
            self.stop_all_audio()
        self._clips = [c for c in self._clips if c.id != entry.id]
        wav_path = resolve_clip_path(entry.file)
        if wav_path.is_file():
            try:
                wav_path.unlink()
            except OSError:
                pass
        delete_snapshot_bundle(paths.clip_sources_dir() / entry.id)
        self._rebuild_clip_list()
        self._persist_and_bind()

    def _start_saved_clip(self, clip_id: str, *, mode: str) -> None:
        entry = next((c for c in self._clips if c.id == clip_id), None)
        if not entry:
            return
        if self._playing_clip_id == clip_id and self._playing_clip_mode == mode:
            self.stop_all_audio()
            return

        # Always stop any active audio (saved clip, picker, or trim dialog) first
        self._clip_play_seq += 1
        self._playing_clip_id = None
        self._playing_clip_mode = None
        self._injector.stop_all()
        self._stop_other_dialog_playback()
        self._sync_clip_playback_buttons()

        wav_path = resolve_clip_path(entry.file)
        if not wav_path.is_file():
            self._set_status_message(t("main.clip_err_missing_wav", name=entry.name), hold_ms=4500, is_error=True)
            return

        is_loop = mode == "loop"
        send_to_mic = mode in ("mic", "loop")
        if send_to_mic:
            self._injector.refresh_apo_status()
            if not self._injector.apo_installed:
                self._set_status_message(t("main.clip_err_apo_disabled"), hold_ms=5000, is_error=True)
                return
            if not self._injector.ensure_ring_ready():
                self._set_status_message(t("main.clip_err_ring_unavailable"), hold_ms=5000, is_error=True)
                return

        mon, mon_vol, mic_vol = self.get_volumes()
        seq = self._clip_play_seq
        self._playing_clip_id = clip_id
        self._playing_clip_mode = mode
        self._sync_clip_playback_buttons()
        if is_loop:
            stop_hk = str(self._config.get("stop_hotkey", "") or "").strip()
            msg = (
                t("main.status_looping_mic", name=entry.name, hk=ltr(stop_hk))
                if stop_hk
                else t("main.status_looping_mic_no_hk", name=entry.name)
            )
            self._set_status_message(msg, hold_ms=86400000, is_error=False)
        else:
            status_key = "main.status_playing_mic" if send_to_mic else "main.status_previewing_clip"
            self._set_status_message(t(status_key, name=entry.name), hold_ms=60000, is_error=False)

        try:
            started = self._injector.play_wav(
                wav_path,
                volume=mon_vol,
                mic_volume=mic_vol,
                send_to_mic=send_to_mic,
                monitor_enabled=mon if send_to_mic else True,
                loop=is_loop,
                on_done=lambda s=seq: self.clip_playback_done.emit(s),
            )
        except Exception as exc:
            self._playing_clip_id = None
            self._playing_clip_mode = None
            self._sync_clip_playback_buttons()
            self._set_status_message(t("main.clip_err_playback_failed", err=exc), hold_ms=5000, is_error=True)
            return

        if not started:
            self._playing_clip_id = None
            self._playing_clip_mode = None
            self._sync_clip_playback_buttons()
            self._set_status_message(t("main.clip_err_playback_failed", err="Empty audio"), hold_ms=4000, is_error=True)

    def play_clip_by_id(self, clip_id: str) -> None:
        self._start_saved_clip(clip_id, mode="mic")

    def loop_clip_by_id(self, clip_id: str) -> None:
        self._start_saved_clip(clip_id, mode="loop")

    def preview_clip_by_id(self, clip_id: str) -> None:
        self._start_saved_clip(clip_id, mode="preview")

    def _on_clip_hotkey_changed(self, clip_id: str, hk: str) -> None:
        for c in self._clips:
            if c.id == clip_id:
                c.hotkey = hk
                break
        self._persist_and_bind()

    def _rebuild_clip_list(self) -> None:
        changer = getattr(self, "_voice_changer", None)
        if changer is not None:
            changer.refresh_clips()
        while self._list_layout.count() > 1:
            item = self._list_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        self._clip_row_buttons.clear()

        n_clips = len(self._clips)
        self._count_lbl.setText(
            t("main.clip_count_one") if n_clips == 1 else t("main.clip_count_many", n=n_clips)
        )

        if not self._clips:
            cap_hk = self._config.get("capture_hotkey", "F9")
            secs = self._buffer_seconds()
            empty_card = QFrame()
            empty_card.setObjectName("EmptyStateCard")
            empty_lay = QVBoxLayout(empty_card)
            empty_lay.setContentsMargins(24, 32, 24, 32)
            empty_lay.setSpacing(6)
            empty = QLabel(t("main.empty_clips", hk=ltr(cap_hk), n=secs))
            empty.setStyleSheet("color: #848a94; font-size: 13px;")
            empty.setWordWrap(True)
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_lay.addWidget(empty)
            self._list_layout.insertWidget(0, empty_card)
            return

        for idx, clip in enumerate(self._clips):
            row_container = QWidget()
            row_container.setObjectName("ClipRow")
            row_container.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            outer_row = QHBoxLayout(row_container)
            outer_row.setContentsMargins(0, 0, 0, 0)
            outer_row.setSpacing(8)

            export_btn = QPushButton(t("main.clip_export_btn"))
            export_btn.setObjectName("ExportCard")
            export_btn.setIcon(_svg_icon("download", "#b4b9c2", 13))
            export_btn.setIconSize(QSize(13, 13))
            export_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
            export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            export_btn.setToolTip(t("main.clip_export_tooltip"))
            export_btn.clicked.connect(lambda _=False, c=clip: self._export_clip_mp3(c))

            card = QFrame()
            card.setObjectName("Card")
            card.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            card.customContextMenuRequested.connect(
                lambda pos, c=clip, w=card: self._show_clip_context_menu(w, pos, c)
            )
            row = QHBoxLayout(card)
            row.setContentsMargins(12, 7, 12, 7)
            row.setSpacing(6)

            info = QVBoxLayout()
            info.setContentsMargins(0, 0, 0, 0)
            info.setSpacing(2)
            name_lbl = QLabel(clip.name)
            name_lbl.setAlignment(_text_align())
            name_lbl.setStyleSheet("font-weight: 700; font-size: 13px; color: #f2f3f5;")
            preset_disp = localize_effect_name(None, clip.preset)
            meta_lbl = QLabel(t("main.clip_meta", dur=clip.duration, preset=preset_disp))
            meta_lbl.setAlignment(_text_align())
            meta_lbl.setStyleSheet(f"color: #b4b9c2; font-family: {_MONO_FONT}; font-size: 11px;")
            info.addWidget(name_lbl)
            info.addWidget(meta_lbl)

            hk_btn = HotkeyCaptureButton(clip.hotkey)
            hk_btn.setToolTip(t("main.clip_hk_tooltip"))
            hk_btn.setMinimumWidth(78)
            hk_btn.hotkey_changed.connect(lambda hk, cid=clip.id: self._on_clip_hotkey_changed(cid, hk))

            preview_btn = QPushButton(t("main.clip_preview_btn"))
            preview_btn.setIcon(_svg_icon("speaker", "#f2f3f5", 13))
            preview_btn.setIconSize(QSize(13, 13))
            preview_btn.setToolTip(t("main.clip_preview_tooltip"))
            preview_btn.clicked.connect(lambda _=False, cid=clip.id: self.preview_clip_by_id(cid))

            play_btn = QPushButton(t("main.clip_play_btn"))
            play_btn.setObjectName("Accent")
            play_btn.setIcon(_svg_icon("mic", "#65d692", 13))
            play_btn.setIconSize(QSize(13, 13))
            play_btn.setToolTip(t("main.clip_play_tooltip"))
            play_btn.clicked.connect(lambda _=False, cid=clip.id: self.play_clip_by_id(cid))

            loop_btn = QPushButton(t("main.clip_loop_btn"))
            loop_btn.setIcon(_svg_icon("loop", "#f2f3f5", 13))
            loop_btn.setIconSize(QSize(13, 13))
            loop_btn.setToolTip(t("main.clip_loop_tooltip"))
            loop_btn.clicked.connect(lambda _=False, cid=clip.id: self.loop_clip_by_id(cid))

            edit_btn = QPushButton(t("main.clip_edit_btn"))
            edit_btn.setIcon(_svg_icon("edit", "#f2f3f5", 13))
            edit_btn.setIconSize(QSize(13, 13))
            edit_btn.setToolTip(t("main.clip_edit_tooltip"))
            edit_btn.clicked.connect(lambda _=False, c=clip: self._edit_clip(c))

            del_btn = QPushButton("")
            del_btn.setObjectName("Danger")
            del_btn.setIcon(_svg_icon("close", "#f28c8c", 13))
            del_btn.setIconSize(QSize(13, 13))
            del_btn.setFixedWidth(32)
            del_btn.setToolTip(t("main.clip_delete_tooltip"))
            del_btn.clicked.connect(lambda _=False, c=clip: self._delete_clip(c))

            row.addLayout(info, 1)
            row.addWidget(hk_btn)
            row.addSpacing(6)
            row.addWidget(preview_btn)
            row.addWidget(play_btn)
            row.addWidget(loop_btn)
            row.addWidget(edit_btn)
            row.addWidget(del_btn)

            outer_row.addWidget(export_btn)
            outer_row.addWidget(card, 1)
            self._clip_row_buttons[clip.id] = (preview_btn, play_btn, loop_btn)
            self._list_layout.insertWidget(idx, row_container)

        self._sync_clip_playback_buttons()
