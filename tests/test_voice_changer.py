"""Fast, fully offline tests for the Dual-Mode Live AI Voice Changer (Wave 4).

Every test in this module is designed to run deterministically with **zero GPU,
zero network access and zero real audio hardware**:

* APO mic-tap / Direct-Mic ring tests use temporary memory-mapped files.
* The AI worker tests spawn the real ``ai_worker/worker.py --mock`` process,
  which is numpy-only (no torch, no CUDA, no downloaded models).
* The DSP/IPC tests only use NumPy.
* The UI smoke test reuses the existing ``QApplication`` (headless-safe).
"""

from __future__ import annotations

import json
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
import wave
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ai_runtime
import ai_voice_client
import hotkeys
import mic_inject
import paths
from ai_worker.dsp import SileroVadGate, SolaCrossfader
from ai_worker.ipc import IPC_CAPACITY, SharedAudioRing


def _wait_until(predicate, timeout_s: float, interval_s: float = 0.01) -> bool:
    deadline = time.perf_counter() + max(0.0, float(timeout_s))
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return predicate()


def _write_tap_ring(
    mm,
    *,
    write_pos: int,
    samples: np.ndarray | None = None,
    rate: int = mic_inject.RING_RATE,
    start: int = 0,
) -> None:
    """Write the exact 64-byte Mic Tap header plus optional float32 samples."""
    if samples is not None and samples.size:
        arr = np.ascontiguousarray(samples, dtype="<f4")
        pos = int(start) % mic_inject.MIC_TAP_CAPACITY
        n = int(arr.size)
        first = min(n, mic_inject.MIC_TAP_CAPACITY - pos)
        off = mic_inject.MIC_TAP_HEADER_BYTES + pos * 4
        mm[off:off + first * 4] = arr[:first].tobytes()
        if first < n:
            rem = n - first
            mm[mic_inject.MIC_TAP_HEADER_BYTES:mic_inject.MIC_TAP_HEADER_BYTES + rem * 4] = (
                arr[first:].tobytes()
            )
    struct.pack_into(
        mic_inject.MIC_TAP_HEADER_FMT,
        mm,
        0,
        mic_inject.MIC_TAP_MAGIC,
        mic_inject.MIC_TAP_VERSION,
        mic_inject.MIC_TAP_CAPACITY,
        int(rate),
        int(write_pos),
        0,  # apo_tick
        0,  # reader_tick
        1,  # owner pid (any value)
        1,  # channels
        2,  # effect version
        0,  # pad
        0,  # blocks
    )


def _read_direct_mic_header(path: Path) -> dict:
    """Read the Direct-Mic APO ``ring.bin`` header fields used by the live mixer."""
    raw = path.read_bytes()[:64]
    return {
        "magic": struct.unpack_from("<I", raw, 0)[0],
        "enabled": struct.unpack_from("<I", raw, 32)[0],
        "mode": struct.unpack_from("<I", raw, 36)[0],
        "gain": struct.unpack_from("<f", raw, 40)[0],
        "mic_gain": struct.unpack_from("<f", raw, 44)[0],
        "write_pos": struct.unpack_from("<Q", raw, 16)[0],
    }


class TestMicTapAndLiveMixer(unittest.TestCase):
    """APO mic-tap reader contract + unified Live Voice / soundboard mixing."""

    def test_mic_tap_reader_read_wraparound_and_heartbeat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tap_path = Path(td) / "mic_tap_ring.bin"
            with open(tap_path, "wb") as fh:
                fh.truncate(mic_inject.MIC_TAP_TOTAL_BYTES)

            start = mic_inject.MIC_TAP_CAPACITY - 536  # 1000 samples straddle the wrap
            samples = np.linspace(-0.75, 0.75, 1000, dtype=np.float32)
            write_pos = start + samples.size

            with open(tap_path, "r+b") as fh:
                import mmap

                with mmap.mmap(fh.fileno(), mic_inject.MIC_TAP_TOTAL_BYTES) as mm:
                    _write_tap_ring(mm, write_pos=start)

                    self.assertEqual(
                        struct.unpack_from("<I", mm, 0)[0], mic_inject.MIC_TAP_MAGIC
                    )

                    reader = mic_inject.MicTapReader(Path(td))
                    try:
                        self.assertTrue(reader.ensure_open(), "MicTapReader refused a valid tap ring")

                        tick_before = struct.unpack_from(
                            "<Q", mm, mic_inject.MIC_TAP_READER_TICK_OFFSET
                        )[0]
                        self.assertEqual(tick_before, 0, "reader_tick must start at zero")

                        # Write new samples after ensure_open() wrapping across MIC_TAP_CAPACITY.
                        _write_tap_ring(mm, write_pos=write_pos, samples=samples, start=start)

                        data, rate = reader.poll_samples(2048)
                        self.assertEqual(rate, mic_inject.RING_RATE)
                        self.assertEqual(data.dtype, np.float32)
                        self.assertEqual(data.size, samples.size)
                        np.testing.assert_array_equal(data, samples)

                        tick_after = struct.unpack_from(
                            "<Q", mm, mic_inject.MIC_TAP_READER_TICK_OFFSET
                        )[0]
                        self.assertGreater(tick_after, 0, "poll_samples() must heartbeat reader_tick")

                        # No new audio: empty read, heartbeat still refreshed.
                        empty, rate2 = reader.poll_samples(2048)
                        self.assertEqual(empty.size, 0)
                        self.assertEqual(rate2, mic_inject.RING_RATE)

                        reader.clear_heartbeat()
                        self.assertEqual(
                            struct.unpack_from(
                                "<Q", mm, mic_inject.MIC_TAP_READER_TICK_OFFSET
                            )[0],
                            0,
                            "clear_heartbeat() must zero reader_tick",
                        )

                        reader.heartbeat()
                        self.assertGreater(
                            struct.unpack_from(
                                "<Q", mm, mic_inject.MIC_TAP_READER_TICK_OFFSET
                            )[0],
                            0,
                        )
                        reader.close()
                        self.assertEqual(
                            struct.unpack_from(
                                "<Q", mm, mic_inject.MIC_TAP_READER_TICK_OFFSET
                            )[0],
                            0,
                            "close() must zero reader_tick so the APO drops MODE_REPLACE",
                        )
                    finally:
                        reader.close()

    def test_apo_testhost_tap_verify_passes(self) -> None:
        testhost = ROOT / "native" / "directmic" / "testhost.exe"
        apo_dll = ROOT / "native" / "directmic" / "clipmic_apo.dll"
        if not testhost.is_file() or not apo_dll.is_file():
            self.skipTest("native testhost.exe / clipmic_apo.dll not built on this machine")

        import subprocess

        proc = subprocess.run(
            [str(testhost), str(apo_dll), "--tap-verify"],
            capture_output=True,
            text=True,
            timeout=90,
            cwd=str(ROOT / "native" / "directmic"),
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        self.assertEqual(
            proc.returncode, 0, f"testhost --tap-verify failed: {output}"
        )
        self.assertIn(
            "tap-verify OK",
            output,
            "MODE_REPLACE tap must be clean (no dry-mic feedback loop)",
        )

    def test_live_mixer_coexists_with_soundboard_and_stop_all(self) -> None:
        injector = mic_inject.MicInjector()
        try:
            with tempfile.TemporaryDirectory() as td:
                injector._ring = mic_inject.DirectMicRing(Path(td))
                ring_path = Path(td) / "ring.bin"

                with mock.patch.object(
                    mic_inject.MicInjector,
                    "apo_installed",
                    new_callable=mock.PropertyMock,
                    return_value=True,
                ):
                    self.assertTrue(
                        injector.start_live_voice(monitor=False),
                        "Live Voice must start when the APO dry tap is installed",
                    )
                    self.assertTrue(injector.live_voice_active)

                    # Pre-fill must latch MODE_REPLACE with mic_gain 0 (no dry leak).
                    self.assertTrue(
                        _wait_until(
                            lambda: ring_path.is_file()
                            and _read_direct_mic_header(ring_path)["write_pos"]
                            >= mic_inject._LIVE_CHUNK_FRAMES,
                            2.0,
                        ),
                        "live mixer never wrote the APO ring",
                    )
                    hdr = _read_direct_mic_header(ring_path)
                    self.assertEqual(hdr["magic"], mic_inject.RING_MAGIC)
                    self.assertEqual(hdr["mode"], mic_inject.MODE_REPLACE)
                    self.assertEqual(hdr["enabled"], 1)
                    self.assertAlmostEqual(hdr["mic_gain"], 0.0, places=6)

                    # Push AI voice samples and prove they land in the ring.
                    sr = mic_inject.RING_RATE
                    t_axis = np.arange(9600, dtype=np.float32) / float(sr)
                    voice = (0.4 * np.sin(2.0 * np.pi * 440.0 * t_axis)).astype(np.float32)
                    injector.push_live_voice_samples(voice)
                    self.assertTrue(
                        _wait_until(
                            lambda: _read_direct_mic_header(ring_path)["write_pos"]
                            >= mic_inject._LIVE_CHUNK_FRAMES + 4800,
                            2.0,
                        ),
                        "AI voice samples were never paced into the APO ring",
                    )
                    hdr = _read_direct_mic_header(ring_path)
                    self.assertEqual(hdr["mode"], mic_inject.MODE_REPLACE)
                    self.assertAlmostEqual(hdr["mic_gain"], 0.0, places=6)
                    self.assertGreater(hdr["write_pos"], 2400)

                    clip = np.full(14400, 0.3, dtype=np.float32)  # 0.3 s soundboard overlay
                    started = injector.play_array(
                        clip, sr, volume=1.0, send_to_mic=True, monitor_enabled=False
                    )
                    self.assertTrue(started, "soundboard overlay refused to play during Live Voice")
                    self.assertIsNotNone(injector._clip_data)
                    time.sleep(0.12)

                    # The overlay must never break MODE_REPLACE / mic_gain=0.
                    hdr = _read_direct_mic_header(ring_path)
                    self.assertEqual(hdr["mode"], mic_inject.MODE_REPLACE)
                    self.assertEqual(hdr["enabled"], 1)
                    self.assertAlmostEqual(hdr["mic_gain"], 0.0, places=6)

                    was_playing = injector.stop_all()
                    self.assertTrue(was_playing)
                    self.assertIsNone(
                        injector._clip_data, "stop_all() must clear the soundboard overlay"
                    )
                    self.assertTrue(
                        injector.live_voice_active,
                        "stop_all() must NOT stop Live Voice while mixing",
                    )
                    time.sleep(0.05)
                    hdr = _read_direct_mic_header(ring_path)
                    self.assertEqual(
                        hdr["mode"],
                        mic_inject.MODE_REPLACE,
                        "live pacer must own the ring after a soundboard stop",
                    )
                    self.assertAlmostEqual(hdr["mic_gain"], 0.0, places=6)

                    injector.stop_live_voice()
                    self.assertFalse(injector.live_voice_active)
                    hdr = _read_direct_mic_header(ring_path)
                    self.assertEqual(hdr["mode"], mic_inject.MODE_ADD)
                    self.assertEqual(hdr["enabled"], 0)
                    self.assertAlmostEqual(hdr["mic_gain"], 1.0, places=6)
                injector.close()
        finally:
            try:
                injector.stop_live_voice()
            finally:
                injector.close()


class TestAiConfigAndRuntime(unittest.TestCase):
    """AI voice config persistence/clamping, GPU presets, downloads, RVC library."""

    def test_ai_config_defaults_and_clamping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"

            # Defaults round-trip exactly through save_config -> load_config.
            hotkeys.save_config(dict(hotkeys.DEFAULT_CONFIG), cfg_path)
            loaded = hotkeys.load_config(cfg_path)
            self.assertTrue(cfg_path.is_file())
            for key in hotkeys.DEFAULT_CONFIG:
                if key.startswith("ai_voice_"):
                    self.assertEqual(
                        loaded[key], hotkeys.DEFAULT_CONFIG[key], f"{key} did not round-trip"
                    )

            hostile = {
                "ai_voice_mode": "CLONE",
                "ai_voice_preset": "HIGH",
                "ai_voice_pitch": 99,
                "ai_voice_vad_threshold": 5.0,
                "ai_voice_index_rate": -3.0,
                "ai_voice_f0_method": "RMVPE",
                "ai_voice_diffusion_steps": 200,
                "ai_voice_monitor": "yes",
                "ai_voice_monitor_volume": 42.0,
                "ai_voice_hotkey": 1234,
                "ai_voice_selected_rvc": 17,
                "ai_voice_selected_clone": None,
            }
            hotkeys.save_config(dict(hotkeys.DEFAULT_CONFIG, **hostile), cfg_path)
            out = hotkeys.load_config(cfg_path)
            self.assertEqual(out["ai_voice_mode"], "clone")
            self.assertEqual(out["ai_voice_preset"], "high")
            self.assertEqual(out["ai_voice_pitch"], 12, "pitch must clamp to +12 semitones")
            self.assertAlmostEqual(out["ai_voice_vad_threshold"], 0.9)
            self.assertAlmostEqual(out["ai_voice_index_rate"], 0.0)
            self.assertEqual(out["ai_voice_f0_method"], "rmvpe")
            self.assertEqual(out["ai_voice_diffusion_steps"], 12)
            self.assertIs(out["ai_voice_monitor"], True)
            self.assertAlmostEqual(out["ai_voice_monitor_volume"], 1.0)
            self.assertEqual(out["ai_voice_hotkey"], hotkeys.DEFAULT_CONFIG["ai_voice_hotkey"])
            self.assertEqual(out["ai_voice_selected_rvc"], "")
            self.assertEqual(out["ai_voice_selected_clone"], "")

            low = {
                "ai_voice_mode": "bogus",
                "ai_voice_preset": "ultra",
                "ai_voice_pitch": -99,
                "ai_voice_vad_threshold": -1.0,
                "ai_voice_index_rate": 4.0,
                "ai_voice_f0_method": "nope",
                "ai_voice_diffusion_steps": 1,
                "ai_voice_monitor_volume": -2.0,
            }
            hotkeys.save_config(dict(hotkeys.DEFAULT_CONFIG, **low), cfg_path)
            out = hotkeys.load_config(cfg_path)
            self.assertEqual(out["ai_voice_mode"], "rvc")
            self.assertEqual(out["ai_voice_preset"], "auto")
            self.assertEqual(out["ai_voice_pitch"], -12)
            self.assertAlmostEqual(out["ai_voice_vad_threshold"], 0.1)
            self.assertAlmostEqual(out["ai_voice_index_rate"], 1.0)
            self.assertEqual(out["ai_voice_f0_method"], "fcpe")
            self.assertEqual(out["ai_voice_diffusion_steps"], 4)
            self.assertAlmostEqual(out["ai_voice_monitor_volume"], 0.0)

            # Non-numeric garbage must never raise or leak through.
            bad = {"ai_voice_pitch": "abc", "ai_voice_vad_threshold": "x",
                   "ai_voice_index_rate": None, "ai_voice_diffusion_steps": "y"}
            hotkeys.save_config(dict(hotkeys.DEFAULT_CONFIG, **bad), cfg_path)
            out = hotkeys.load_config(cfg_path)
            self.assertEqual(out["ai_voice_pitch"], 0)
            self.assertAlmostEqual(out["ai_voice_vad_threshold"], 0.45)
            self.assertAlmostEqual(out["ai_voice_index_rate"], 0.5)
            self.assertEqual(out["ai_voice_diffusion_steps"], 6)

    def test_gpu_preset_recommendations(self) -> None:
        low = ai_runtime.GpuInfo(
            vendor="nvidia", name="GTX 1650", vram_total_mb=4096, cuda_supported=True
        )
        mid = ai_runtime.GpuInfo(
            vendor="nvidia", name="NVIDIA GeForce RTX 4060", vram_total_mb=8192,
            cuda_supported=True,
        )
        high = ai_runtime.GpuInfo(
            vendor="nvidia", name="NVIDIA GeForce RTX 4070", vram_total_mb=12288,
            cuda_supported=True,
        )
        amd = ai_runtime._build_gpu_info(
            vendor="amd", name="AMD Radeon RX 7900 XT", vram_total_mb=16384,
            cuda_supported=False,
        )
        cpu_only = ai_runtime._build_gpu_info(
            vendor="unknown", name="No NVIDIA GPU detected", vram_total_mb=0
        )

        self.assertEqual(ai_runtime.recommend_preset(low), "low_vram")
        self.assertEqual(ai_runtime.recommend_preset(mid), "balanced")
        self.assertEqual(ai_runtime.recommend_preset(high), "high")
        self.assertEqual(ai_runtime.recommend_preset(cpu_only), "low_vram")
        self.assertFalse(amd.cuda_supported)
        self.assertFalse(cpu_only.cuda_supported)
        self.assertIn("CUDA unavailable", amd.tier_label)
        self.assertEqual(amd.recommended_preset, "high")

        low_p = ai_runtime.preset_params("low_vram")
        mid_p = ai_runtime.preset_params("balanced")
        high_p = ai_runtime.preset_params("high")
        expected_keys = {
            "preset", "fp16", "f0_method", "rvc_block_ms", "rvc_extra_time_s",
            "seedvc_block_ms", "seedvc_extra_time_s", "diffusion_steps",
        }
        self.assertEqual(set(low_p), expected_keys)
        self.assertEqual(low_p["preset"], "low_vram")
        self.assertEqual(mid_p["preset"], "balanced")
        self.assertEqual(high_p["preset"], "high")
        self.assertEqual(low_p["f0_method"], "fcpe")
        self.assertEqual(mid_p["f0_method"], "rmvpe")
        self.assertEqual(high_p["f0_method"], "rmvpe")
        self.assertGreater(low_p["rvc_block_ms"], mid_p["rvc_block_ms"])
        self.assertGreater(mid_p["rvc_block_ms"], high_p["rvc_block_ms"])
        self.assertLess(low_p["diffusion_steps"], high_p["diffusion_steps"])
        self.assertTrue(high_p["fp16"])

        # "auto" must resolve from the GPU (never raise, never return an unknown preset).
        for gpu, expected in ((low, "low_vram"), (mid, "balanced"), (high, "high"),
                              (cpu_only, "low_vram")):
            resolved = ai_runtime.preset_params("auto", gpu)
            self.assertEqual(resolved["preset"], expected)
            self.assertEqual(resolved, ai_runtime.preset_params(expected))
        self.assertEqual(ai_runtime.preset_params("auto", amd)["preset"], "high")
        self.assertEqual(ai_runtime.preset_params("does-not-exist", cpu_only)["preset"],
                         "low_vram")

    def test_download_url_allowlist(self) -> None:
        trusted = (
            "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip",
            "https://objects.githubusercontent.com/github-production-release-asset/1/2.zip",
            "https://huggingface.co/ClipMic/voices/resolve/main/hero.pth",
            "https://cdn-lfs.hf.co/repos/ab/cd/blob",
            "https://us.aws.cdn.hf.co/repos/ab/cd/blob",
            "https://eu.aws.cdn.hf.co/repos/ab/cd/blob",
            "https://transfer.xethub.hf.co/repos/ab/cd/blob",
            "https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp311-cp311-win_amd64.whl",
            "https://download-r2.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp311-cp311-win_amd64.whl",
            "https://files.pythonhosted.org/packages/x/y/z.whl",
        )
        for url in trusted:
            self.assertEqual(ai_runtime._validate_download_url(url), url)

        rejected = (
            "http://github.com/x.zip",
            "ftp://huggingface.co/x",
            "https://evil.example.com/x.zip",
            "https://evil-hf.co/x.zip",
            "https://hf.co/x.zip",
            "https://us.aws.cdn.hf.co.evil.example.com/x.zip",
            "https://github.com@evil.example.com/x.zip",  # userinfo spoofing
            "https://user:pass@github.com/x.zip",
            "https://github.com.evil.example.com/x.zip",
            "https://github.com:8443/x.zip",
            "https://github.com/../secret.zip",
            "https://github.com/",
            "https://github.com./x.zip",
            "github.com/x.zip",
            "",
        )
        for url in rejected:
            with self.assertRaises(
                ai_runtime.UntrustedDownloadError, msg=f"accepted unsafe URL {url!r}"
            ):
                ai_runtime._validate_download_url(url)

        self.assertTrue(issubclass(ai_runtime.UntrustedDownloadError, ValueError))
        child_env = ai_runtime._child_env()
        self.assertEqual(child_env.get("UV_SYSTEM_CERTS"), "true")
        self.assertEqual(child_env.get("UV_NATIVE_TLS"), "true")

    def test_import_rvc_voice_zip_slip_rejected_and_valid_zip_imported(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            voices = tmp / "voices"
            evil_sentinel = tmp / "evil.pth"

            with mock.patch.object(paths, "ai_rvc_voices_dir", lambda: voices):
                # 1. Zip-slip: "../evil.pth" must be rejected before extraction.
                slip = tmp / "slip.zip"
                with zipfile.ZipFile(slip, "w") as zf:
                    zf.writestr("../evil.pth", b"pwned")
                    zf.writestr("hero.index", b"index")
                with self.assertRaises(ValueError):
                    ai_runtime.import_rvc_voice(slip, "Slip")
                self.assertFalse(
                    evil_sentinel.exists(), "zip-slip archive escaped the voice directory"
                )

                # 2. Absolute paths are rejected too.
                absolute = tmp / "absolute.zip"
                with zipfile.ZipFile(absolute, "w") as zf:
                    zf.writestr("/evil.pth", b"pwned")
                with self.assertRaises(ValueError):
                    ai_runtime.import_rvc_voice(absolute, "Absolute")

                # 3. No .pth model inside the archive.
                no_model = tmp / "no_model.zip"
                with zipfile.ZipFile(no_model, "w") as zf:
                    zf.writestr("readme.txt", b"hi")
                    zf.writestr("voice.index", b"index")
                with self.assertRaises(ValueError):
                    ai_runtime.import_rvc_voice(no_model, "Empty")

                # 4. A valid pack imports, lists, renames and deletes cleanly.
                good = tmp / "hero_pack.zip"
                with zipfile.ZipFile(good, "w") as zf:
                    zf.writestr("hero.pth", b"fake-rvc-weights" * 2048)
                    zf.writestr("hero.index", b"fake-index" * 512)
                entry = ai_runtime.import_rvc_voice(good, "Hero")
                self.assertEqual(entry["id"], "hero")
                self.assertEqual(entry["name"], "Hero")
                self.assertTrue(Path(entry["pth_path"]).is_file())
                self.assertTrue(Path(entry["index_path"]).is_file())
                self.assertEqual(Path(entry["pth_path"]).name, "model.pth")
                self.assertGreater(entry["size_mb"], 0.0)

                listed = ai_runtime.list_rvc_voices()
                self.assertEqual([item["id"] for item in listed], ["hero"])
                self.assertEqual(listed[0]["name"], "Hero")

                self.assertTrue(ai_runtime.rename_rvc_voice("hero", "Hero Two"))
                listed = ai_runtime.list_rvc_voices()
                self.assertEqual(listed[0]["name"], "Hero Two")
                self.assertEqual(listed[0]["id"], "hero", "folder ids must stay stable")

                self.assertTrue(ai_runtime.delete_rvc_voice("hero"))
                self.assertEqual(ai_runtime.list_rvc_voices(), [])
                self.assertFalse(ai_runtime.delete_rvc_voice("hero"))
                self.assertFalse(ai_runtime.rename_rvc_voice("nope", "X"))
                self.assertEqual(list(voices.iterdir()), [], "voice dir must be cleaned up")


class TestDspAndIpc(unittest.TestCase):
    """Shared-memory ring + streaming DSP primitives (pure NumPy)."""

    def test_shared_audio_ring_roundtrip_and_wraparound(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ring_path = Path(td) / "ipc_in.bin"
            writer = SharedAudioRing(ring_path, create=True)
            try:
                reader = SharedAudioRing(ring_path, create=False)
            except Exception:
                writer.close()
                raise

            try:
                total = 72_000  # > IPC_CAPACITY (65536) to force a wrap
                self.assertGreater(total, IPC_CAPACITY)
                signal = np.linspace(-0.95, 0.95, total, dtype=np.float32)
                block = 24_000
                offset = 0
                while offset < total:
                    chunk = signal[offset:offset + block]
                    written = writer.write(chunk)
                    self.assertEqual(written, chunk.size)
                    got, rate = reader.read(block)
                    self.assertEqual(rate, 48_000)
                    self.assertEqual(got.size, chunk.size)
                    self.assertTrue(
                        np.array_equal(got, chunk),
                        f"ring readback diverged after {offset + chunk.size} frames",
                    )
                    offset += chunk.size
                self.assertEqual(writer.available(), 0)
            finally:
                reader.close()
                writer.close()

    def test_sola_crossfader_continuous_no_nan(self) -> None:
        crossfader = SolaCrossfader(sample_rate=48000, crossfade_ms=10.0, search_ms=10.0)
        sr = 48000
        block = 2400  # 50 ms
        chunk_count = 10
        chunks = []
        outputs = []
        phase = 0.0
        for _ in range(chunk_count):
            t_axis = (np.arange(block, dtype=np.float32) + phase) / float(sr)
            chunks.append((0.5 * np.sin(2.0 * np.pi * 440.0 * t_axis)).astype(np.float32))
            phase += block
            out = crossfader.process(chunks[-1])
            self.assertEqual(out.size, block, "SOLA must never drift (exact block length)")
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(out)), "SOLA emitted NaN/Inf")
            self.assertLessEqual(float(np.max(np.abs(out))), 1.0)
            self.assertGreater(float(np.max(np.abs(out))), 0.1)
            self.assertGreaterEqual(crossfader.last_offset, 0)
            self.assertGreaterEqual(crossfader.last_correlation, 0.0)
            self.assertLessEqual(crossfader.last_correlation, 1.0)
            outputs.append(out)

        for index in range(1, chunk_count):
            jump = abs(float(outputs[index][0]) - float(outputs[index - 1][-1]))
            self.assertLess(
                jump,
                0.1,
                f"discontinuity of {jump:.4f} at chunk boundary {index}",
            )

        merged = np.concatenate(outputs)
        internal = float(np.max(np.abs(np.diff(merged))))
        self.assertLess(internal, 0.1, "SOLA output contains a click")

        # Hostile input: NaN/Inf must be scrubbed, never propagated.
        dirty = np.array([0.0, np.nan, np.inf, -np.inf, 0.5] * 10, dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(crossfader.process(dirty))))
        self.assertEqual(crossfader.process(np.zeros(0, dtype=np.float32)).size, 0)

    def test_silero_vad_energy_fallback_gate_and_hangover(self) -> None:
        gate = SileroVadGate(None)
        self.assertFalse(gate.using_onnx, "energy fallback expected without silero_vad.onnx")

        sr = 16000
        t_axis = np.arange(1600, dtype=np.float32) / float(sr)
        speech = (0.5 * np.sin(2.0 * np.pi * 300.0 * t_axis)).astype(np.float32)
        silence = np.zeros(1600, dtype=np.float32)

        speaking, prob = gate.process_16k(speech, threshold=0.45, hangover_ms=150.0)
        self.assertTrue(speaking, "loud speech must open the VAD gate")
        self.assertGreater(prob, 0.8)

        # Within the hangover window the gate stays open even on silence.
        speaking, prob = gate.process_16k(silence, threshold=0.45, hangover_ms=150.0)
        self.assertEqual(prob, 0.0)
        self.assertTrue(speaking, "gate must hold open during hangover")

        time.sleep(0.30)
        speaking, prob = gate.process_16k(silence, threshold=0.45, hangover_ms=150.0)
        self.assertEqual(prob, 0.0)
        self.assertFalse(speaking, "gate must close once the hangover expires")

        # A fresh silent gate never opens.
        fresh = SileroVadGate(None)
        speaking, _prob = fresh.process_16k(silence, threshold=0.45, hangover_ms=150.0)
        self.assertFalse(speaking)
        fresh.reset()
        speaking, _prob = fresh.process_16k(np.zeros(0, dtype=np.float32), threshold=0.45)
        self.assertFalse(speaking)


class _FakeInjector:
    """Records the Live Voice handshake without touching any audio device."""

    def __init__(self) -> None:
        self.apo_installed = True
        self.live = False
        self.monitor = (False, 0.85)
        self.stop_calls = 0
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []

    def start_live_voice(self, monitor: bool = False, monitor_volume: float = 0.85) -> bool:
        self.live = True
        self.monitor = (bool(monitor), float(monitor_volume))
        return True

    def stop_live_voice(self) -> None:
        with self._lock:
            self.stop_calls += 1
        self.live = False
        self.stop_event.set()

    def set_live_monitor(self, enabled: bool, volume=None) -> None:
        self.monitor = (bool(enabled), self.monitor[1] if volume is None else float(volume))

    def push_live_voice_samples(self, samples) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1).copy()
        if arr.size:
            with self._lock:
                self._chunks.append(arr)

    def drain(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            merged = np.concatenate(self._chunks)
            self._chunks.clear()
        return merged

    def frame_count(self) -> int:
        with self._lock:
            return int(sum(chunk.size for chunk in self._chunks))


class _FakeTapReader:
    """Stand-in for MicTapReader: synthesizes a continuous 440 Hz dry mic."""

    def __init__(self, *_args, **_kwargs) -> None:
        self._pos = 0
        self.closed = False

    def ensure_open(self) -> bool:
        return True

    def poll_samples(self, max_frames: int = 4800):
        frames = min(int(max_frames), 2400)
        idx = np.arange(self._pos, self._pos + frames, dtype=np.float32)
        self._pos += frames
        data = (0.5 * np.sin(2.0 * np.pi * 440.0 * idx / 48000.0)).astype(np.float32)
        time.sleep(0.005)  # ~10x realtime; keeps the test fast without flooding
        return data, 48000

    def heartbeat(self) -> None:
        return None

    def clear_heartbeat(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class TestAiVoiceClientMockWorker(unittest.TestCase):
    """End-to-end supervision of the real (--mock) AI worker process."""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix="clipmic-ai-test-"))
        self.addCleanup(self._cleanup_tmp)

        self.ipc_dir = self._tmp / "ipc"
        self.models_dir = self._tmp / "models"
        self.voices_dir = self._tmp / "voices"
        for directory in (self.ipc_dir, self.models_dir, self.voices_dir):
            directory.mkdir(parents=True, exist_ok=True)

        for attr, value in (
            ("ai_ipc_dir", lambda: self.ipc_dir),
            ("ai_models_dir", lambda: self.models_dir),
        ):
            patcher = mock.patch.object(paths, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        tap_patcher = mock.patch.object(ai_voice_client, "MicTapReader", _FakeTapReader)
        tap_patcher.start()
        self.addCleanup(tap_patcher.stop)

        self.injector = _FakeInjector()
        self.errors: list[str] = []
        self.states: list[bool] = []
        self._errors_lock = threading.Lock()
        self.client = ai_voice_client.AiVoiceClient(
            self.injector,
            on_state_changed=self._on_state,
            on_error=self._on_error,
        )
        self.addCleanup(self.client.shutdown)

        self.voice_pth = self.voices_dir / "hero.pth"
        self.voice_pth.write_bytes(b"fake-rvc-weights" * 16)
        self.voice_index = self.voices_dir / "hero.index"
        self.voice_index.write_bytes(b"fake-index" * 8)

    def _cleanup_tmp(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _on_error(self, message: str) -> None:
        with self._errors_lock:
            self.errors.append(str(message))

    def _on_state(self, active: bool) -> None:
        self.states.append(bool(active))

    def _errors_matching(self, needle: str) -> list[str]:
        with self._errors_lock:
            return [text for text in self.errors if needle.lower() in text.lower()]

    def _start_worker(self) -> None:
        self.assertTrue(
            self.client.start_worker(python_exe=Path(sys.executable), extra_args=["--mock"]),
            f"mock AI worker failed to start; errors={self.errors}",
        )
        self.assertTrue(self.client.worker_running)
        self.assertTrue(self.client.mock, "worker must report mock=True")
        self.assertEqual(self.client.device, "mock")

    def test_mock_worker_handshake_live_audio_conversion_oom_and_crash(self) -> None:
        # 1. Ready handshake -------------------------------------------------
        self._start_worker()

        # 2. Engine load -----------------------------------------------------
        self.assertTrue(
            self.client.load_voice(
                "rvc",
                self.voice_pth,
                index_path=str(self.voice_index),
                params={"pitch": 0, "vad_threshold": 0.45},
            ),
            f"load_voice failed; errors={self.errors}",
        )
        self.assertEqual(self.client.active_mode, "rvc")
        loaded = self.client.engine_loaded
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.get("mode"), "rvc")

        # 3. Live round-trip: fake dry mic -> worker -> injector -------------
        self.assertTrue(
            self.client.start_live(use_apo_tap=True),
            f"start_live failed; errors={self.errors}",
        )
        self.assertTrue(self.client.live_active)
        self.assertTrue(self.injector.live)
        self.assertTrue(self.states and self.states[-1] is True)

        self.assertTrue(
            _wait_until(lambda: self.injector.frame_count() >= 4800, 5.0),
            "converted AI voice never reached the injector",
        )
        converted = self.injector.drain()
        self.assertGreater(converted.size, 0)
        self.assertTrue(np.all(np.isfinite(converted)), "worker emitted NaN/Inf")
        self.assertGreater(float(np.max(np.abs(converted))), 0.001)
        self.assertEqual(converted.dtype, np.float32)

        # 4. Offline clip conversion writes a real WAV -----------------------
        src_wav = self._tmp / "src.wav"
        dst_wav = self._tmp / "converted.wav"
        with wave.open(str(src_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            t_axis = np.arange(8000, dtype=np.float32) / 48000.0
            pcm = (0.4 * np.sin(2.0 * np.pi * 220.0 * t_axis) * 32767.0).astype(np.int16)
            wf.writeframes(pcm.tobytes())

        done = threading.Event()
        result: dict = {}

        def _on_convert(ok: bool, detail: str) -> None:
            result["ok"] = bool(ok)
            result["detail"] = str(detail)
            done.set()

        self.client.convert_clip_async(
            src_wav,
            dst_wav,
            "rvc",
            self.voice_pth,
            index_path=str(self.voice_index),
            params={"pitch": 0},
            on_done=_on_convert,
        )
        self.assertTrue(done.wait(30.0), "convert_clip_async never called on_done")
        self.assertTrue(result.get("ok"), f"conversion failed: {result.get('detail')}")
        self.assertTrue(dst_wav.is_file())
        self.assertGreater(dst_wav.stat().st_size, 44)
        with wave.open(str(dst_wav), "rb") as wf:
            self.assertGreater(wf.getnframes(), 0)
            self.assertEqual(wf.getframerate(), 48000)

        # 5. Simulated GPU OOM: dry mic back in <200 ms, worker survives -----
        self.injector.stop_event.clear()
        stop_before = self.injector.stop_calls
        oom_sent = time.perf_counter()
        self.assertTrue(self.client.simulate_oom(), "simulate_oom was not delivered")
        self.assertTrue(
            self.injector.stop_event.wait(1.0),
            "OOM fallback never restored the dry microphone",
        )
        elapsed = time.perf_counter() - oom_sent
        self.assertLess(elapsed, 0.2, f"OOM dry-mic recovery took {elapsed * 1000:.0f} ms")
        self.assertGreater(self.injector.stop_calls, stop_before)
        self.assertFalse(self.client.live_active)
        self.assertFalse(self.injector.live)
        self.assertTrue(
            _wait_until(lambda: bool(self._errors_matching("GPU error")), 1.0),
            f"errors={self.errors}",
        )
        self.assertTrue(self.client.worker_running, "worker must survive a simulated OOM")
        self.assertTrue(self.client.ping(timeout_s=3.0), "worker stopped answering ping")

        # ...and it recovers: reload + restart live streaming.
        self.assertTrue(self.client.load_voice("rvc", self.voice_pth))
        self.assertTrue(self.client.start_live(use_apo_tap=True))
        self.assertTrue(_wait_until(lambda: self.injector.frame_count() >= 2400, 5.0))

        # 6. Hard crash: kill() -> dry mic back in <250 ms -------------------
        self.injector.stop_event.clear()
        stop_before = self.injector.stop_calls
        proc = self.client._proc
        self.assertIsNotNone(proc)
        kill_started = time.perf_counter()
        proc.kill()
        self.assertTrue(
            self.injector.stop_event.wait(1.5),
            "crash recovery never restored the dry microphone",
        )
        crash_elapsed = time.perf_counter() - kill_started
        self.assertLess(
            crash_elapsed, 0.25, f"crash dry-mic recovery took {crash_elapsed * 1000:.0f} ms"
        )
        self.assertGreater(self.injector.stop_calls, stop_before)
        self.assertFalse(self.client.live_active)
        self.assertFalse(self.client.worker_running)
        self.assertTrue(
            _wait_until(lambda: bool(self._errors_matching("worker")), 1.0),
            f"crash was not reported; errors={self.errors}",
        )


class TestVoiceChangerUiSmoke(unittest.TestCase):
    """Headless construction / i18n / APO banner / shutdown smoke test."""

    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        import i18n

        i18n.set_lang("en")
        self.addCleanup(i18n.set_lang, "en")

    def test_widget_retranslate_apo_banner_and_shutdown(self) -> None:
        import i18n
        import voice_changer_ui

        fake_gpu = ai_runtime.GpuInfo(
            vendor="nvidia", name="NVIDIA GeForce RTX 4060", vram_total_mb=8192,
            cuda_supported=True, recommended_preset="balanced",
        )
        config = dict(hotkeys.DEFAULT_CONFIG)
        persisted: list[bool] = []

        for attr, value in (
            ("detect_gpu", lambda: fake_gpu),
            ("is_ai_pack_installed", lambda: False),
            ("list_rvc_voices", lambda: []),
            ("list_clone_refs", lambda: []),
        ):
            patcher = mock.patch.object(ai_runtime, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        widget = voice_changer_ui.VoiceChangerWidget(
            _FakeInjector(),
            config,
            lambda: [],
            on_config_changed=lambda: persisted.append(True),
        )
        try:
            self.assertIsNotNone(widget)
            self.assertEqual(widget.objectName(), "VoiceChangerPage")

            # EN: every label matches the English catalog.
            en_banner = widget._apo_banner_lbl.text()
            self.assertEqual(en_banner, i18n.t("ai.apo_banner_text"))
            self.assertTrue(en_banner.strip())
            self.assertEqual(
                widget._setup_title.text(), i18n.t("ai.setup_title")
            )

            # Dry tap missing -> amber banner visible.
            widget.refresh_apo_status({"dry_tap_ready": False, "active": False})
            self.assertFalse(
                widget._apo_banner.isHidden(), "APO banner must show when the dry tap is absent"
            )

            # Dry tap ready -> banner hidden.
            widget.refresh_apo_status({"dry_tap_ready": True, "active": True})
            self.assertTrue(
                widget._apo_banner.isHidden(), "APO banner must hide once the dry tap is ready"
            )

            # AR: RTL layout + translated text, then back to EN.
            i18n.set_lang("ar")
            widget.retranslate_ui()
            from PySide6.QtCore import Qt

            self.assertEqual(
                widget.layoutDirection(), Qt.LayoutDirection.RightToLeft,
                "Arabic must switch the widget to RTL",
            )
            ar_banner = widget._apo_banner_lbl.text()
            self.assertEqual(ar_banner, i18n.t("ai.apo_banner_text"))
            self.assertNotEqual(ar_banner, en_banner)
            self.assertEqual(widget._setup_title.text(), i18n.t("ai.setup_title"))

            i18n.set_lang("en")
            widget.retranslate_ui()
            self.assertEqual(
                widget.layoutDirection(), Qt.LayoutDirection.LeftToRight
            )
            self.assertEqual(widget._apo_banner_lbl.text(), en_banner)

            # banner state must survive a language switch
            widget.refresh_apo_status({"dry_tap_ready": True})
            self.assertTrue(widget._apo_banner.isHidden())

            # Tips drawer toggles cleanly
            self.assertTrue(widget._tips_panel.isHidden())
            widget._tips_btn.setChecked(True)
            self.assertFalse(widget._tips_panel.isHidden())
            self.assertIn("10-second", widget._tips_lbl.text())
            widget._tips_btn.setChecked(False)
            self.assertTrue(widget._tips_panel.isHidden())

            # Community RVC catalog drawer opens, filters, and translates cleanly
            self.assertTrue(widget._catalog_panel.isHidden())
            widget._catalog_toggle_btn.setChecked(True)
            self.assertFalse(widget._catalog_panel.isHidden())
            self.assertGreaterEqual(widget._catalog_list_lay.count(), 20)
            widget._set_catalog_category("arab_stars")
            self.assertGreaterEqual(widget._catalog_list_lay.count(), 10)
            widget._catalog_search.setText("Amr Diab")
            self.assertEqual(widget._catalog_list_lay.count(), 2)  # 1 row + stretch
        finally:
            widget.shutdown()

        self.assertTrue(widget._shutting_down, "shutdown() must latch the shutting-down flag")
        self.assertIsNone(widget._client)

    def test_community_rvc_catalog_urls_and_download_reuse(self) -> None:
        self.assertGreaterEqual(len(ai_runtime.COMMUNITY_RVC_VOICES), 20)
        seen_ids: set[str] = set()
        for item in ai_runtime.COMMUNITY_RVC_VOICES:
            cid = item["id"]
            self.assertNotIn(cid, seen_ids)
            seen_ids.add(cid)
            self.assertTrue(item["name_en"].strip())
            self.assertTrue(item["name_ar"].strip())
            self.assertEqual(ai_runtime._validate_download_url(item["url"]), item["url"])
            if item.get("index_url"):
                self.assertEqual(
                    ai_runtime._validate_download_url(item["index_url"]), item["index_url"]
                )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            voices_dir = tmp / "voices"
            temp_dir = tmp / "temp"
            voices_dir.mkdir()
            temp_dir.mkdir()
            downloads: list[str] = []

            def _fake_download(url, dst_path, **kwargs):
                downloads.append(url)
                p = Path(dst_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                if p.suffix.lower() == ".zip":
                    with zipfile.ZipFile(p, "w") as zf:
                        zf.writestr("voice/model.pth", b"FAKE_PTH_DATA" * 4096)
                else:
                    p.write_bytes(b"FAKE_PTH_DATA" * 4096)
                return p

            with (
                mock.patch.object(paths, "ai_rvc_voices_dir", lambda: voices_dir),
                mock.patch.object(ai_runtime, "_ai_temp_dir", lambda: temp_dir),
                mock.patch.object(ai_runtime, "_download_file", side_effect=_fake_download),
            ):
                entry = ai_runtime.download_community_rvc_voice("spongebob")
                self.assertEqual(entry["catalog_id"], "spongebob")
                self.assertTrue(Path(entry["pth_path"]).is_file())
                self.assertEqual(len(downloads), 1)

                catalog = ai_runtime.list_community_rvc_voices()
                sb = next(c for c in catalog if c["id"] == "spongebob")
                self.assertTrue(sb["installed"])
                self.assertEqual(sb["installed_id"], entry["id"])

                # Second call reuses the already-installed copy without re-downloading.
                reused = ai_runtime.download_community_rvc_voice("spongebob")
                self.assertEqual(reused["id"], entry["id"])
                self.assertEqual(len(downloads), 1)

                # Non-ASCII display name still stores under the clean catalog_id folder slug.
                ar_entry = ai_runtime.download_community_rvc_voice(
                    "amr_diab", display_name="عمرو دياب"
                )
                self.assertEqual(ar_entry["id"], "amr_diab")
                self.assertEqual(ar_entry["name"], "عمرو دياب")

    def test_rvc_hpf_and_streaming_window_alignment(self) -> None:
        from ai_worker.rvc_engine import (
            MODEL_SR,
            RvcRealtimeEngine,
            _CONTENTVEC_HOP_16K,
            _align_f0_frames,
            _build_hpf_sos,
            _coarse_pitch,
            _sosfilt_cascade,
        )

        # Official RVC coarse pitch MUST map unvoiced (0 Hz) frames to bin 1 (never untrained bin 0).
        cp = _coarse_pitch(np.array([0.0, 20.0, 50.0, 180.0, 1100.0, 2000.0], dtype=np.float32))
        self.assertEqual(int(cp[0]), 1)
        self.assertEqual(int(cp[1]), 1)
        self.assertGreaterEqual(int(cp.min()), 1)
        self.assertLessEqual(int(cp.max()), 255)
        self.assertGreater(int(cp[3]), int(cp[2]))

        # F0 frame alignment must slice/pad without time-stretching frames.
        f0_aligned = _align_f0_frames(np.array([100.0, 120.0, 140.0, 160.0], dtype=np.float32), 3)
        self.assertEqual(f0_aligned.tolist(), [100.0, 120.0, 140.0])
        f0_padded = _align_f0_frames(np.array([100.0, 120.0], dtype=np.float32), 4)
        self.assertEqual(f0_padded.tolist(), [100.0, 120.0, 0.0, 0.0])

        # Female / character Ready Voices carry smart suggested pitch offsets.
        self.assertEqual(ai_runtime._CATALOG_SUGGESTED_PITCH.get("nancy_ajram"), 8)
        self.assertEqual(ai_runtime._CATALOG_SUGGESTED_PITCH.get("banderitax", 0), 0)

        # 55 Hz 5th-order Butterworth HPF must suppress 25 Hz rumble and pass 220 Hz voice.
        sos = _build_hpf_sos()
        t_axis = np.arange(MODEL_SR, dtype=np.float64) / float(MODEL_SR)
        rumble = np.sin(2.0 * np.pi * 25.0 * t_axis).astype(np.float32)
        voice = np.sin(2.0 * np.pi * 220.0 * t_axis).astype(np.float32)
        y_rumble, _ = _sosfilt_cascade(sos, rumble)
        y_voice, _ = _sosfilt_cascade(sos, voice)
        # Measure steady-state tail (skip initial transient).
        rms_rumble = float(np.sqrt(np.mean(y_rumble[4000:] ** 2)))
        rms_voice = float(np.sqrt(np.mean(y_voice[4000:] ** 2)))
        self.assertLess(rms_rumble, 0.05)
        self.assertGreater(rms_voice, 0.65)

        # Streaming window must stay aligned to ContentVec's 320-sample (20 ms) stride.
        eng = RvcRealtimeEngine(Path("."), device="cpu", fp16=False)
        eng.update_params({"block_ms": 120.0, "extra_time_s": 0.50})
        win = eng._streaming_window_samples(1200)
        self.assertEqual(win % _CONTENTVEC_HOP_16K, 0)
        self.assertGreaterEqual(win, int(MODEL_SR * 0.68))
        dec_frames = eng._streaming_decode_frames(5760 + 1200)
        self.assertGreaterEqual(dec_frames, 26)
        self.assertLess(dec_frames, win // 160)

    def test_clone_prep_audio_cut_and_mute_helpers(self) -> None:
        import clone_prep_dialog as cpd

        sr = 22050
        t_axis = np.arange(sr * 10, dtype=np.float32) / float(sr)
        sig = (0.5 * np.sin(2.0 * np.pi * 220.0 * t_axis)).astype(np.float32)

        # Overlapping & out-of-range mute spans merge and clamp to [1.0, 9.0]
        merged = cpd.merge_mute_regions([(0.0, 2.0), (4.0, 5.5), (5.0, 6.0), (8.5, 12.0)], 1.0, 9.0)
        self.assertEqual(merged, [(1.0, 2.0), (4.0, 6.0), (8.5, 9.0)])

        eff_cut = cpd.compute_effective_duration_s(1.0, 9.0, merged, remove_muted=True)
        eff_sil = cpd.compute_effective_duration_s(1.0, 9.0, merged, remove_muted=False)
        self.assertAlmostEqual(eff_cut, 4.5, places=3)
        self.assertAlmostEqual(eff_sil, 8.0, places=3)

        # Mode 1: Cut out muted parts seamlessly
        out_cut = cpd.render_clone_audio(sig, sr, 1.0, 9.0, [(3.0, 5.0)], remove_muted=True, fade_ms=15.0)
        self.assertEqual(out_cut.dtype, np.float32)
        self.assertEqual(out_cut.ndim, 1)
        # 8 s trimmed - 2 s cut - 0.015 s crossfade overlap = ~5.985 s
        self.assertAlmostEqual(out_cut.size / float(sr), 5.985, delta=0.03)
        self.assertFalse(np.isnan(out_cut).any())

        # Mode 2: Silence muted parts in-place without changing duration
        out_sil = cpd.render_clone_audio(sig, sr, 1.0, 9.0, [(3.0, 5.0)], remove_muted=False, fade_ms=15.0)
        self.assertAlmostEqual(out_sil.size / float(sr), 8.0, delta=0.01)
        # Middle of muted span [2.0s..4.0s inside the [1..9] slice] must be pure silence
        mid_muted = out_sil[int(2.2 * sr) : int(3.8 * sr)]
        self.assertLess(float(np.max(np.abs(mid_muted))), 1e-6)
        # Unmuted speech must remain intact
        unmuted_part = out_sil[int(0.5 * sr) : int(1.5 * sr)]
        self.assertGreater(float(np.max(np.abs(unmuted_part))), 0.4)

        # Entirely muted selection returns empty audio cleanly
        empty = cpd.render_clone_audio(sig, sr, 1.0, 5.0, [(0.0, 10.0)], remove_muted=True)
        self.assertEqual(empty.size, 0)

    def test_clone_prep_dialog_waveform_and_export_smoke(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        import clone_prep_dialog as cpd
        import effects

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src_wav = tmp / "sample_voice.wav"
            sr = 22050
            t_axis = np.arange(sr * 12, dtype=np.float32) / float(sr)
            sig = (0.4 * np.sin(2.0 * np.pi * 180.0 * t_axis)).astype(np.float32)
            effects.write_wav(src_wav, sig, sr)

            with mock.patch.object(paths, "temp_dir", lambda: tmp):
                dlg = cpd.ClonePrepDialog(src_wav, injector=None, default_name="My Voice")
                try:
                    # Wait for background FFmpeg decode (up to 5 s)
                    deadline = time.monotonic() + 5.0
                    while not dlg._ready and time.monotonic() < deadline:
                        app.processEvents()
                        time.sleep(0.02)
                    self.assertTrue(dlg._ready, "ClonePrepDialog should decode test WAV")
                    s, e = dlg._waveform.trim_range()
                    self.assertAlmostEqual(s, 0.0, places=2)
                    self.assertAlmostEqual(e, 12.0, places=1)
                    # Add two mute regions, verify effective duration and undo history
                    dlg._waveform.add_mute_region(2.0, 4.0)
                    self.assertAlmostEqual(dlg._eff_dur, 10.0, delta=0.1)
                    self.assertNotIn("ss", dlg._dur_badge.text())
                    dlg._waveform.add_mute_region(3.5, 5.0)  # overlaps & merges -> [2.0, 5.0]
                    self.assertAlmostEqual(dlg._eff_dur, 9.0, delta=0.1)
                    dlg._waveform.undo_mute()  # restores exact pre-merge [2.0, 4.0]!
                    self.assertEqual(dlg._waveform.mute_regions(), [(2.0, 4.0)])
                    self.assertAlmostEqual(dlg._eff_dur, 10.0, delta=0.1)

                    # Export cleaned WAV via _on_use
                    dlg._on_use()
                    self.assertIsNotNone(dlg.result_wav)
                    self.assertTrue(dlg.result_wav.is_file())
                    self.assertEqual(dlg.result_name, "My Voice")
                    out_audio, out_sr = effects.read_wav(dlg.result_wav)
                    self.assertEqual(out_sr, 22050)
                    self.assertAlmostEqual(len(out_audio) / float(out_sr), 9.985, delta=0.1)
                finally:
                    dlg.close()
                    app.processEvents()

    def test_clip_tester_preview_bar_and_optional_save(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        import effects
        import voice_changer_ui as vcui

        app = QApplication.instance() or QApplication([])
        played: list[Path] = []
        saved: list[tuple[Path, str]] = []

        class _FakeInjector:
            def play_wav(self, wav_path, **kwargs):
                played.append(Path(wav_path))
                return True

            def stop(self):
                return None

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src_wav = tmp / "orig.wav"
            res_wav = tmp / "converted.wav"
            sr = 22050
            tone = (0.3 * np.sin(2.0 * np.pi * 200.0 * np.arange(sr, dtype=np.float32) / sr)).astype(
                np.float32
            )
            effects.write_wav(src_wav, tone, sr)
            effects.write_wav(res_wav, tone, sr)

            with (
                mock.patch.object(vcui.VoiceChangerWidget, "_start_gpu_detection", lambda self: None),
                mock.patch.object(ai_runtime, "list_rvc_voices", lambda: []),
                mock.patch.object(ai_runtime, "list_clone_refs", lambda: []),
            ):
                w = vcui.VoiceChangerWidget(
                    injector=_FakeInjector(),
                    config=dict(hotkeys.DEFAULT_CONFIG),
                    clips_provider=lambda: [],
                    on_clip_cloned=lambda p, name: saved.append((Path(p), name)),
                )
            try:
                self.assertTrue(w._test_result_bar.isHidden())
                w._test_source_wav = src_wav
                w._test_source_is_temp = False
                w._test_voice_label = "Amr Diab"
                w._on_convert_done(True, str(res_wav), "My Clip")
                self.assertFalse(w._test_result_bar.isHidden())
                # Auto-played converted result
                self.assertEqual(played[-1], res_wav)
                # Not auto-saved to soundboard until user clicks Save
                self.assertEqual(len(saved), 0)
                # Can A/B play original
                w._toggle_test_preview("orig")
                self.assertEqual(played[-1], src_wav)
                # Clicking Save adopts into soundboard
                w._save_test_result_to_soundboard()
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved[0][0], res_wav)
                self.assertIn("Amr Diab", saved[0][1])
                self.assertFalse(w._test_save_btn.isEnabled())
            finally:
                w.shutdown()
                app.processEvents()
            # Temp result WAV cleaned up, non-temp original untouched
            self.assertFalse(res_wav.exists())
            self.assertTrue(src_wav.exists())


if __name__ == "__main__":  # pragma: no cover
    unittest.main(verbosity=2)
