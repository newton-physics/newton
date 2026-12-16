# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Live MP4 recording for the OptiX viewer (R or Shift+R starts, T stops).

Frames never stall rendering: a kernel packs the tonemapped frame into RGB bytes on the
render stream, a separate copy stream moves them into one of a few pinned host buffers while
the next frames render, and an ffmpeg writer thread takes each buffer once its copy has
completed. When the encoder falls
behind, the viewer is never slowed: a frame that finds no free buffer is skipped, and the next
captured frame is repeated to cover the skipped interval, so the video keeps its timeline.
If recording ends before another capture, the last encoded frame fills the remaining interval.

The video runs at a fixed frame rate in simulation time, so it plays back smoothly at the
simulated speed however fast the window renders, and pauses add no frozen frames. The H.264
High-profile, yuv420p, fast-start MP4 output plays inline in Slack and browsers.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from tempfile import mkstemp

import numpy as np
import warp as wp

from .kernels import pack_rgb8_frame

logger = logging.getLogger(__name__)

OUTPUT_DIRECTORY = Path.home() / "Videos" / "NewtonRecordings"
_SLOTS = 4  # frames in flight between the GPU and the encoder


class _FpsOverlay:
    def __init__(self, height: int):
        from PIL import ImageFont

        size = max(12, round(height / 45))
        try:
            self.font = ImageFont.load_default(size=size)
        except TypeError:
            # Pillow before 10.1 only provides a fixed-size bitmap default.
            self.font = ImageFont.load_default()
        self.margin = max(2, size // 3)
        self.label = None
        self.badge = None

    def draw(self, frame: np.ndarray, fps: float) -> None:
        label = f"{fps:.1f} FPS" if fps > 0.0 else "- FPS"
        if label != self.label:
            from PIL import Image, ImageDraw

            left, top, right, bottom = self.font.getbbox(label)
            pad = max(2, self.margin // 2)
            badge = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad), color=28)
            ImageDraw.Draw(badge).text((pad - left, pad - top), label, font=self.font, fill=255)
            self.badge = np.asarray(badge)
            self.label = label
        h, w = self.badge.shape
        patch = frame[self.margin : self.margin + h, self.margin : self.margin + w]
        patch[:] = self.badge[: patch.shape[0], : patch.shape[1], None]


class _Slot:
    def __init__(self, height: int, width: int, device):
        self.gpu = wp.empty((height, width, 3), dtype=wp.uint8, device=device)
        self.host = wp.empty((height, width, 3), dtype=wp.uint8, device="cpu", pinned=True)
        self.repeats = 1  # video frames this rendered frame fills
        self.viewer_fps = 0.0
        self.packed = wp.Event(device)
        self.copied = wp.Event(device)


class LiveMp4Recorder:
    """Record the OptiX viewer's tonemapped frames to MP4 through ffmpeg."""

    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._output_path: Path | None = None
        self._pending_path: Path | None = None
        self._slots: list[_Slot] = []
        self._free: queue.Queue[_Slot] = queue.Queue()
        self._ready: queue.Queue[_Slot | int] = queue.Queue()
        self._wrote_frame = threading.Event()
        self._writer: threading.Thread | None = None
        self._shape = (0, 0)
        self._copy_stream: wp.Stream | None = None
        self._fps = 60.0
        self._fps_overlay: _FpsOverlay | None = None
        self._start_time: float | None = None
        self._next_frame = 0
        self._observed_frames = 0
        self._last_time: float | None = None
        self.dropped = 0

    @property
    def is_recording(self) -> bool:
        return self._proc is not None

    @staticmethod
    def _nvenc_args(ffmpeg_exe: str, width: int, height: int) -> list[str] | None:
        """Return H.264 NVENC options if the executable can use the hardware encoder.

        Quality 28 is about 3x smaller than 18 at SSIM 0.99 on path-traced 1080p footage.
        """
        # Probe the actual cropped video dimensions. NVENC has hardware-dependent size limits.
        size = f"{width // 2 * 2}x{height // 2 * 2}"
        # Probe with the exact options recording uses: older FFmpeg builds reject the p6 preset.
        args = ["-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "28", "-b:v", "0"]
        try:
            probe = subprocess.run(
                [
                    ffmpeg_exe, "-v", "error", "-f", "lavfi", "-i", f"color=s={size}",
                    "-frames:v", "1", *args, "-f", "null", "-",
                ],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
            )  # fmt: skip
            if probe.returncode == 0:
                return args
        except (OSError, subprocess.TimeoutExpired):
            pass
        return None

    def _select_encoder(self, width: int, height: int) -> tuple[str, list[str]] | None:
        software = ["-c:v", "libx264", "-preset", "medium", "-crf", "26"]
        if configured := os.environ.get("IMAGEIO_FFMPEG_EXE"):
            return configured, self._nvenc_args(configured, width, height) or software

        # A bundled executable can lack NVENC even when the host executable supports it.
        system = shutil.which("ffmpeg")
        if system is not None and (args := self._nvenc_args(system, width, height)) is not None:
            return system, args

        try:
            import imageio_ffmpeg  # noqa: PLC0415

            bundled = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            bundled = None
        if bundled is not None and bundled != system and (args := self._nvenc_args(bundled, width, height)) is not None:
            return bundled, args

        fallback = bundled or system
        if fallback is not None:
            return fallback, software
        return None

    def start(self, width: int, height: int, fps: float = 60.0, *, show_fps: bool = False) -> Path | None:
        """Start recording to a timestamped file in :data:`OUTPUT_DIRECTORY`.

        Returns the output path, or ``None`` if recording could not start, for example because
        no FFmpeg executable was found on ``PATH`` or in ``imageio-ffmpeg``, or the frame is too small.
        """
        if self.is_recording:
            return self._output_path
        width, height = int(width), int(height)
        if width < 2 or height < 2:
            logger.warning("Recording requires a frame width and height of at least two pixels.")
            return None
        encoder = self._select_encoder(width, height)
        if encoder is None:
            logger.warning("Recording requires FFmpeg on PATH or the imageio-ffmpeg package.")
            return None
        ffmpeg_exe, encoder_args = encoder
        self._fps_overlay = _FpsOverlay(height) if show_fps else None
        self._fps = max(1.0, float(fps))
        # Keep reading the pipe while the encoder initializes, without enlarging
        # the pinned GPU-copy buffers. Limit the queue for high resolutions.
        input_queue = max(1, min(8, (48 * 1024**2) // (width * height * 3)))
        cmd = [
            ffmpeg_exe, "-y", "-thread_queue_size", str(input_queue),
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", f"{self._fps:.3f}", "-i", "-", "-an",
            # yuv420p needs even dimensions; High profile with fast start plays inline in Slack.
            "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", *encoder_args,
            "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4",
        ]  # fmt: skip
        pending_path = None
        try:
            OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            fd, pending_name = mkstemp(prefix=f"optix_recording_{stamp}_", suffix=".mp4.part", dir=OUTPUT_DIRECTORY)
            pending_path = Path(pending_name)
            os.close(fd)
            output_path = pending_path.with_suffix("")
            if output_path.exists():
                raise FileExistsError(f"Recording destination already exists: {output_path}")
            self._proc = subprocess.Popen(
                [*cmd, str(pending_path)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
        except OSError as error:
            logger.warning("Could not start OptiX recording: %s", error)
            if pending_path is not None:
                self._discard_pending_file(pending_path)
            return None
        self._shape = (height, width)
        self._output_path = output_path
        self._pending_path = pending_path
        self._start_time = None
        self._last_time = None
        self._next_frame = 0
        self._observed_frames = 0
        self._wrote_frame.clear()
        self.dropped = 0
        self._writer = threading.Thread(
            target=self._writer_loop,
            args=(self._proc, self._ready, self._free, self._fps_overlay, self._wrote_frame),
            name="optix-mp4-writer",
            daemon=True,
        )
        self._writer.start()
        return output_path

    @staticmethod
    def _writer_loop(process, ready, free, overlay, wrote_frame):
        last_slot = None
        last_frame = None

        def write_frames(frame, repeats):
            if process.poll() is not None:
                return False
            try:
                for _ in range(repeats):
                    if process.stdin.write(frame) != frame.nbytes:
                        return False
                    wrote_frame.set()
            except (OSError, ValueError):
                # The encoder exited or the pipe was shut down during close.
                return False
            return True

        while not isinstance(item := ready.get(), int):
            slot = item
            # Keep the wait on the encoder thread so a pending transfer never stalls tracing.
            wp.synchronize_event(slot.copied)
            pixels = slot.host.numpy()
            if overlay is not None:
                overlay.draw(pixels, slot.viewer_fps)
            frame = memoryview(pixels)
            if write_frames(frame, slot.repeats):
                if last_slot is not None:
                    free.put(last_slot)
                # Reserve the buffer so a final repeat needs no extra host copy.
                last_slot, last_frame = slot, frame
            else:
                free.put(slot)
        if item and last_frame is not None:
            write_frames(last_frame, item)
        if last_slot is not None:
            free.put(last_slot)
        # Close inside the writer so a stalled encoder is bounded by stop()'s join timeout.
        try:
            process.stdin.close()
        except (BrokenPipeError, ValueError, OSError):
            pass

    def capture(self, ldr: wp.array2d[wp.vec4], stream: wp.Stream, time: float, *, viewer_fps: float = 0.0) -> None:
        """Queue the tonemapped frame at simulation ``time`` [s]; never waits for the GPU."""
        if not self.is_recording or tuple(ldr.shape) != self._shape:
            return
        # Fill the video frames up to this simulation time; skip frames of an unchanged time.
        if self._start_time is None:
            self._start_time = time
        elif time < self._last_time:
            # Simulation time restarted (example reset): continue the video timeline.
            self._start_time = time - self._observed_frames / self._fps
        self._last_time = time
        frame = round((time - self._start_time) * self._fps)
        self._observed_frames = max(self._observed_frames, frame + 1)
        if frame < self._next_frame:
            return
        repeats = frame - self._next_frame + 1
        if not self._slots:
            self._copy_stream = wp.Stream(ldr.device)
            self._slots = [_Slot(*self._shape, ldr.device) for _ in range(_SLOTS)]
            for slot in self._slots:
                self._free.put(slot)
        try:
            slot = self._free.get_nowait()
        except queue.Empty:
            # The encoder is behind: skip this frame. ``_next_frame`` stays put, so the
            # next captured frame also covers this interval and the timeline is kept.
            self.dropped += 1
            return
        self._next_frame = frame + 1
        slot.repeats = repeats
        slot.viewer_fps = viewer_fps
        # Only the cheap pack runs on the render stream; the next frame may overwrite ``ldr``.
        with wp.ScopedStream(stream, sync_enter=False):
            wp.launch(pack_rgb8_frame, dim=self._shape, inputs=[ldr, 0.5], outputs=[slot.gpu])
        stream.record_event(slot.packed)
        self._copy_stream.wait_event(slot.packed)
        wp.copy(slot.host, slot.gpu, stream=self._copy_stream)
        self._copy_stream.record_event(slot.copied)
        self._ready.put(slot)

    def stop(self) -> Path | None:
        """Write the queued frames, finish the file, and return its path, or ``None``."""
        if not self.is_recording:
            return None
        process = self._proc
        writer = self._writer
        self._ready.put(self._observed_frames - self._next_frame)
        writer.join(timeout=30.0)
        try:
            if writer.is_alive():
                process.kill()
                writer.join(timeout=1.0)
            status = process.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            process.kill()
            status = process.wait()
        self._proc = None
        self._writer = None
        self._slots = []
        self._free = queue.Queue()
        self._ready = queue.Queue()
        self._copy_stream = None
        wrote_frame = self._wrote_frame.is_set()
        self._wrote_frame = threading.Event()
        output_path, self._output_path = self._output_path, None
        pending_path, self._pending_path = self._pending_path, None
        if status != 0:
            logger.warning("FFmpeg could not finish the OptiX recording (exit code %s): %s", status, output_path)
        elif not wrote_frame:
            logger.info("No frames were recorded.")
        else:
            try:
                pending_path.replace(output_path)
            except OSError as error:
                logger.warning("Could not publish the OptiX recording: %s", error)
            else:
                return output_path
        self._discard_pending_file(pending_path)
        return None

    @staticmethod
    def _discard_pending_file(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            logger.warning("Could not remove the unfinished OptiX recording: %s", error)
