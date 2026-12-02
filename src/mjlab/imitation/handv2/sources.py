"""Unified RGB / RGB-D frame sources: offline video, local webcam, RealSense, and ROS2 queue."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import threading
import time
from typing import Protocol

import cv2
import numpy as np

from mjlab.imitation.handv2.types import CameraIntrinsics, RGBDFrame


class FrameSource(Protocol):
  @property
  def fps(self) -> float: ...

  def read(self) -> RGBDFrame | None: ...

  def close(self) -> None: ...


class VideoFileSource:
  """Reads RGB frames sequentially from an offline video file (MP4/MOV/AVI)."""

  def __init__(self, path: str | Path, max_frames: int | None = None) -> None:
    self.path = Path(path)
    if not self.path.exists():
      raise FileNotFoundError(f"Video file not found: {self.path}")
    self._cap = cv2.VideoCapture(str(self.path))
    if not self._cap.isOpened():
      raise RuntimeError(f"Failed to open video file: {self.path}")
    fps = float(self._cap.get(cv2.CAP_PROP_FPS))
    self._fps = fps if fps > 1.0 else 30.0
    self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
    self.max_frames = max_frames
    self._idx = 0

  @property
  def fps(self) -> float:
    return self._fps

  def read(self) -> RGBDFrame | None:
    if self.max_frames is not None and self._idx >= self.max_frames:
      return None
    ok, bgr = self._cap.read()
    if not ok or bgr is None:
      return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ts = self._idx / self._fps
    frame = RGBDFrame(rgb=rgb, timestamp_s=ts, frame_idx=self._idx)
    self._idx += 1
    return frame

  def close(self) -> None:
    if self._cap is not None:
      self._cap.release()


class WebcamSource:
  """Reads live RGB frames from a local USB / laptop webcam for simulation testing."""

  def __init__(
    self,
    camera_id: int = 0,
    width: int = 640,
    height: int = 480,
    fps: float = 30.0,
  ) -> None:
    self.camera_id = camera_id
    self._cap = cv2.VideoCapture(camera_id)
    if not self._cap.isOpened():
      raise RuntimeError(
        f"Failed to open local webcam index {camera_id}. "
        "Check that a camera is connected (/dev/video*) and accessible."
      )
    self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    self._cap.set(cv2.CAP_PROP_FPS, fps)
    self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    actual_fps = float(self._cap.get(cv2.CAP_PROP_FPS))
    self._fps = actual_fps if actual_fps > 1.0 else fps
    self._t0 = time.monotonic()
    self._idx = 0

  @property
  def fps(self) -> float:
    return self._fps

  def read(self) -> RGBDFrame | None:
    ok, bgr = self._cap.read()
    if not ok or bgr is None:
      return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ts = time.monotonic() - self._t0
    frame = RGBDFrame(rgb=rgb, timestamp_s=ts, frame_idx=self._idx)
    self._idx += 1
    return frame

  def close(self) -> None:
    if self._cap is not None:
      self._cap.release()


class RealSenseRGBDSource:
  """Aligned RGB + Depth source for Intel RealSense head cameras (D435i / D455).

  Lazily imports ``pyrealsense2`` so machines without RealSense SDK can still
  use offline video, local webcams, and ROS2 topics seamlessly.
  """

  def __init__(
    self,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
  ) -> None:
    try:
      import pyrealsense2 as rs  # type: ignore[import-not-found]
    except ImportError as exc:
      raise ImportError(
        "pyrealsense2 is required for RealSenseRGBDSource. "
        "Install it with `pip install pyrealsense2` or use ROS2 RGB-D topics."
      ) from exc
    self._rs = rs
    self._pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    profile = self._pipeline.start(cfg)
    self._align = rs.align(rs.stream.color)
    depth_sensor = profile.get_device().first_depth_sensor()
    self._depth_scale = float(depth_sensor.get_depth_scale())
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intr = color_stream.get_intrinsics()
    self._intrinsics = CameraIntrinsics(
      fx=float(intr.fx),
      fy=float(intr.fy),
      cx=float(intr.ppx),
      cy=float(intr.ppy),
      width=int(intr.width),
      height=int(intr.height),
    )
    self._fps = float(fps)
    self._t0 = time.monotonic()
    self._idx = 0

  @property
  def fps(self) -> float:
    return self._fps

  def read(self) -> RGBDFrame | None:
    frames = self._pipeline.wait_for_frames(timeout_ms=2000)
    aligned = self._align.process(frames)
    color_frame = aligned.get_color_frame()
    depth_frame = aligned.get_depth_frame()
    if not color_frame or not depth_frame:
      return None
    rgb = np.asanyarray(color_frame.get_data())
    depth_m = (
      np.asanyarray(depth_frame.get_data()).astype(np.float32) * self._depth_scale
    )
    ts = time.monotonic() - self._t0
    out = RGBDFrame(
      rgb=rgb,
      depth_m=depth_m,
      intrinsics=self._intrinsics,
      timestamp_s=ts,
      frame_idx=self._idx,
    )
    self._idx += 1
    return out

  def close(self) -> None:
    self._pipeline.stop()


class BerxelRGBDSource:
  """Native RGB + hardware-registered aligned Depth source for Berxel iHawk100/Hawk.

  Uses BerxelPython SDK (``BerxelSdkDriver``) directly without requiring ROS 2.
  Automatically rescales 1280x800 factory intrinsics when streaming at 640x400.
  """

  DEFAULT_BERXEL_ROOT = Path(
    "/home/robot-zhao/work/FoundationPose-camera_live/"
    "camera_calibration/berxel_recalibrate_yuuu/BerxelPython"
  )

  def __init__(
    self,
    berxel_root: str | Path | None = None,
    device_index: int = 0,
    enable_depth: bool = True,
    fps: float = 30.0,
  ) -> None:
    import os
    import sys

    root = Path(
      berxel_root
      or os.environ.get("BERXEL_PYTHON_ROOT", "")
      or self.DEFAULT_BERXEL_ROOT
    ).expanduser().resolve()
    if not root.is_dir():
      raise FileNotFoundError(
        f"BerxelPython SDK root not found: {root}. "
        "Pass --berxel-root or set BERXEL_PYTHON_ROOT."
      )

    # Ensure Berxel shared libraries are discoverable before importing SDK.
    lib_dir = root / "BerxelSdkDriver" / "libs" / "linux"
    if lib_dir.is_dir():
      cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
      if str(lib_dir) not in cur_ld.split(":"):
        os.environ["LD_LIBRARY_PATH"] = (
          f"{lib_dir}:{cur_ld}" if cur_ld else str(lib_dir)
        )
    for p in (str(root), str(root / "BerxelSdkDriver")):
      if p not in sys.path:
        sys.path.insert(0, p)

    from BerxelSdkDriver.BerxelHawkContext import BerxelHawkContext  # type: ignore[import-not-found]
    from BerxelSdkDriver.BerxelHawkDefines import (  # type: ignore[import-not-found]
      BerxelHawkPixelType,
      BerxelHawkStreamType,
    )

    self._pixel_type = BerxelHawkPixelType
    self._enable_depth = bool(enable_depth)
    self._fps = float(fps)
    self._ctx = BerxelHawkContext()
    self._ctx.initCamera()
    devs = self._ctx.getDeviceList()
    if not devs:
      self._ctx.destroyCamera()
      raise RuntimeError("No Berxel camera detected over USB.")
    self._dev = self._ctx.openDevice(devs[int(device_index)])
    if self._dev is None:
      self._ctx.destroyCamera()
      raise RuntimeError(f"Failed to open Berxel device #{device_index}.")

    st_color = BerxelHawkStreamType.forward_dict["BERXEL_HAWK_COLOR_STREAM"]
    st_depth = BerxelHawkStreamType.forward_dict["BERXEL_HAWK_DEPTH_STREAM"]
    self._stream_flag = st_color | (st_depth if self._enable_depth else 0)
    for st in ([st_color, st_depth] if self._enable_depth else [st_color]):
      try:
        mode = self._dev.getCurrentFrameMode(st)
        self._dev.setFrameMode(st, mode)
      except Exception:
        pass
    try:
      self._dev.setRegistrationEnable(True)
      self._dev.setFrameSync(False)
      self._dev.setDenoiseStatus(True)
    except Exception:
      pass

    ret = self._dev.startStreams(self._stream_flag)
    if ret != 0:
      self.close()
      raise RuntimeError(f"Berxel startStreams failed with code {ret}")

    # Warm up streams briefly so first read succeeds immediately.
    t_end = time.monotonic() + 0.6
    while time.monotonic() < t_end:
      f = self._dev.readColorFrame(30)
      if f is not None:
        self._dev.releaseFrame(f)
      if self._enable_depth:
        fd = self._dev.readDepthFrame(30)
        if fd is not None:
          self._dev.releaseFrame(fd)
      time.sleep(0.01)

    self._raw_intr = None
    try:
      params = self._dev.getDeviceIntriscParams()
      if params is not None:
        c = params.colorIntrinsicParams
        self._raw_intr = (float(c.fx), float(c.fy), float(c.cx), float(c.cy))
    except Exception:
      pass

    self._intrinsics: CameraIntrinsics | None = None
    self._t0 = time.monotonic()
    self._idx = 0

    # Background capture thread keeps only the freshest RGB-D pair so slow
    # perception frames never build up USB queue latency.
    self._stop_evt = threading.Event()
    self._frame_cond = threading.Condition()
    self._latest_frame: RGBDFrame | None = None
    self._last_delivered_idx: int = -1
    self._reader_thread = threading.Thread(
      target=self._capture_loop, name="berxel-capture", daemon=True
    )
    self._reader_thread.start()

  @property
  def fps(self) -> float:
    return self._fps

  def _resolve_intrinsics(self, width: int, height: int) -> CameraIntrinsics | None:
    if self._intrinsics is not None:
      return self._intrinsics
    if self._raw_intr is None:
      return None
    fx, fy, cx, cy = self._raw_intr
    # Factory intrinsics on iHawk100 are often reported at full 1280x800 resolution.
    sx = 0.5 if cx > width * 0.75 else 1.0
    sy = 0.5 if cy > height * 0.75 else 1.0
    self._intrinsics = CameraIntrinsics(
      fx=fx * sx,
      fy=fy * sy,
      cx=cx * sx,
      cy=cy * sy,
      width=width,
      height=height,
    )
    return self._intrinsics

  def _read_hardware_once(self) -> RGBDFrame | None:
    if self._dev is None:
      return None
    cframe = self._dev.readColorFrame(40)
    if cframe is None:
      return None
    try:
      w = int(cframe.getWidth())
      h = int(cframe.getHeight())
      buf = cframe.getDataAsUint8()
      if buf is None:
        return None
      rgb = np.ndarray(shape=(h, w, 3), dtype=np.uint8, buffer=buf).copy()
    finally:
      self._dev.releaseFrame(cframe)

    depth_m: np.ndarray | None = None
    if self._enable_depth:
      dframe = self._dev.readDepthFrame(25)
      if dframe is not None:
        try:
          dw = int(dframe.getWidth())
          dh = int(dframe.getHeight())
          dbuf = dframe.getDataAsUint16()
          if dbuf is not None:
            raw_u16 = np.ndarray(shape=(dh, dw), dtype=np.uint16, buffer=dbuf).copy()
            ptype = int(dframe.getPixelType())
            div = (
              8.0
              if ptype
              == int(
                self._pixel_type.forward_dict[
                  "BERXEL_HAWK_PIXEL_TYPE_DEP_16BIT_13I_3D"
                ]
              )
              else 16.0
            )
            # Convert millimeters -> meters.
            depth_m = (raw_u16.astype(np.float32) / (div * 1000.0)).astype(np.float32)
        finally:
          self._dev.releaseFrame(dframe)

    intr = self._resolve_intrinsics(rgb.shape[1], rgb.shape[0])
    ts = time.monotonic() - self._t0
    out = RGBDFrame(
      rgb=rgb,
      depth_m=depth_m,
      intrinsics=intr,
      timestamp_s=ts,
      frame_idx=self._idx,
    )
    self._idx += 1
    return out

  def _capture_loop(self) -> None:
    while not self._stop_evt.is_set():
      frame = self._read_hardware_once()
      if frame is None:
        time.sleep(0.002)
        continue
      with self._frame_cond:
        self._latest_frame = frame
        self._frame_cond.notify_all()

  def read(self) -> RGBDFrame | None:
    with self._frame_cond:
      if (
        self._latest_frame is None
        or self._latest_frame.frame_idx == self._last_delivered_idx
      ):
        self._frame_cond.wait(timeout=0.05)
      frame = self._latest_frame
      if frame is None or frame.frame_idx == self._last_delivered_idx:
        return None
      self._last_delivered_idx = frame.frame_idx
      return frame

  def close(self) -> None:
    self._stop_evt.set()
    with self._frame_cond:
      self._frame_cond.notify_all()
    if getattr(self, "_reader_thread", None) is not None and self._reader_thread.is_alive():
      self._reader_thread.join(timeout=0.6)
    if self._dev is not None:
      try:
        self._dev.stopStream(self._stream_flag)
      except Exception:
        pass
    if self._ctx is not None and self._dev is not None:
      try:
        self._ctx.clsoeDevice(self._dev)
      except Exception:
        pass
    if self._ctx is not None:
      try:
        self._ctx.destroyCamera()
      except Exception:
        pass
    self._dev = None
    self._ctx = None


class CallbackRGBDSource:
  """Thread-safe latest-frame buffer for ROS2 RGB-D topics or external streams."""

  def __init__(self, fps: float = 30.0) -> None:
    self._fps = float(fps)
    self._lock = threading.Lock()
    self._buf: deque[RGBDFrame] = deque(maxlen=1)
    self._idx = 0

  @property
  def fps(self) -> float:
    return self._fps

  def push(
    self,
    rgb: np.ndarray,
    depth_m: np.ndarray | None = None,
    intrinsics: CameraIntrinsics | None = None,
    timestamp_s: float | None = None,
  ) -> None:
    ts = time.monotonic() if timestamp_s is None else float(timestamp_s)
    with self._lock:
      self._buf.append(
        RGBDFrame(
          rgb=rgb,
          depth_m=depth_m,
          intrinsics=intrinsics,
          timestamp_s=ts,
          frame_idx=self._idx,
        )
      )
      self._idx += 1

  def read(self) -> RGBDFrame | None:
    with self._lock:
      if not self._buf:
        return None
      return self._buf.popleft()

  def close(self) -> None:
    with self._lock:
      self._buf.clear()
