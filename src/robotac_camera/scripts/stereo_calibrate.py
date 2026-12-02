#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""屏幕双目相机棋盘格采集、标定和校正验证。"""

import argparse
import importlib.util
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import numpy as np


BOARD_SIZE = (11, 8)
SQUARE_SIZE_M = 0.015
IMAGE_SIZE = (640, 480)
HEAD_J11_DEG = -32.0
HEAD_J12_DEG = 0.0
CAPTURE_FRAMES = 4
CAPTURE_TIMEOUT_S = 12.0
DEFAULT_TARGET_PAIRS = 20
DEFAULT_MEASURE_SAMPLES = 5
DEFAULT_RECORD_DIR = Path("/home/elephant/robotac_records/task10/stereo")
MINIMUM_CALIBRATION_PAIRS = 15
MAX_STEREO_RMS_PX = 2.0
MAX_EPIPOLAR_MEDIAN_PX = 1.5
MAX_EPIPOLAR_P95_PX = 3.0
MAX_DEPTH_SCALE_ERROR_PCT = 15.0
MAX_DEPTH_EPIPOLAR_P95_PX = 2.0


class CalibrationError(ValueError):
    """双目数据、标定结果或运行环境不满足要求。"""


def _argus_process_environment(environment=None):
    """Keep ROS/CUDA paths; avoid forwarding EGL to a remote/virtual X display.

    This Jetson has been verified with physical :0 and without DISPLAY.
    Change only the GStreamer child environment, leaving the caller's preview
    and other applications untouched.
    """
    child = dict(os.environ if environment is None else environment)
    display = child.get("DISPLAY", "").strip()
    if display and display not in (":0", ":0.0", "unix:0", "unix:0.0"):
        child.pop("DISPLAY", None)
        child.pop("XAUTHORITY", None)
    return child


class PersistentArgusPair:
    """启动两路Argus一次并持续读取已经旋转180度的BGR画面。"""

    def __init__(
        self,
        width: int = IMAGE_SIZE[0],
        height: int = IMAGE_SIZE[1],
        startup_timeout: float = CAPTURE_TIMEOUT_S,
        popen_factory: Any = None,
        which_fn: Any = None,
    ):
        self.width = int(width)
        self.height = int(height)
        self.startup_timeout = float(startup_timeout)
        if self.width <= 0 or self.height <= 0 or self.startup_timeout <= 0.0:
            raise CalibrationError("持续Argus取流参数无效")
        self.frame_bytes = self.width * self.height * 3
        self._popen_factory = subprocess.Popen if popen_factory is None else popen_factory
        self._which_fn = shutil.which if which_fn is None else which_fn
        self._processes = {}
        self._queues = {0: queue.Queue(maxsize=1), 1: queue.Queue(maxsize=1)}
        self._threads = []
        self._errors = {}
        self._stderr_tail = {0: b"", 1: b""}
        self._stop = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._started = False

    def _command(self, executable: str, sensor_id: int) -> list:
        caps = (
            "video/x-raw(memory:NVMM),width=(int){},height=(int){},"
            "format=(string)NV12,framerate=(fraction)30/1"
        ).format(self.width, self.height)
        return [
            executable,
            "-q",
            "nvarguscamerasrc",
            "sensor-id={}".format(sensor_id),
            "!",
            caps,
            "!",
            "nvvidconv",
            "flip-method=2",
            "!",
            "video/x-raw,format=(string)BGRx",
            "!",
            "videoconvert",
            "!",
            "video/x-raw,format=(string)BGR",
            "!",
            "fdsink",
            "fd=1",
            "sync=false",
        ]

    @staticmethod
    def _read_exact(stream: Any, size: int):
        chunks = []
        remaining = int(size)
        while remaining > 0:
            chunk = stream.read(remaining)
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _replace_latest(self, sensor_id: int, frame: np.ndarray) -> None:
        destination = self._queues[sensor_id]
        try:
            destination.put_nowait(frame)
            return
        except queue.Full:
            pass
        try:
            destination.get_nowait()
        except queue.Empty:
            pass
        try:
            destination.put_nowait(frame)
        except queue.Full:
            pass

    def _read_frames(self, sensor_id: int, process: Any) -> None:
        try:
            while not self._stop.is_set():
                payload = self._read_exact(process.stdout, self.frame_bytes)
                if payload is None:
                    break
                frame = np.frombuffer(payload, dtype=np.uint8).reshape(
                    self.height, self.width, 3
                )
                self._replace_latest(sensor_id, frame.copy())
        except BaseException as exc:
            if not self._stop.is_set():
                self._errors[sensor_id] = "{}: {}".format(type(exc).__name__, exc)
        finally:
            if not self._stop.is_set() and sensor_id not in self._errors:
                self._errors[sensor_id] = "持续取流意外结束，退出码={}".format(
                    process.poll()
                )

    def _drain_stderr(self, sensor_id: int, process: Any) -> None:
        stream = getattr(process, "stderr", None)
        if stream is None:
            return
        try:
            while not self._stop.is_set():
                chunk = stream.read(4096)
                if not chunk:
                    break
                self._stderr_tail[sensor_id] = (
                    self._stderr_tail[sensor_id] + chunk
                )[-8192:]
        except (OSError, ValueError):
            return

    def _spawn(self, executable: str, sensor_id: int) -> None:
        if self._stop.is_set():
            raise CalibrationError("持续Argus取流已停止")
        try:
            process = self._popen_factory(
                self._command(executable, sensor_id),
                env=_argus_process_environment(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except Exception as exc:
            raise CalibrationError(
                "无法启动sensor-id={}持续取流：{}".format(sensor_id, exc)
            ) from exc
        self._processes[sensor_id] = process
        if getattr(process, "stdout", None) is None:
            raise CalibrationError("sensor-id={}没有原始帧输出管道".format(sensor_id))
        reader = threading.Thread(
            target=self._read_frames,
            args=(sensor_id, process),
            name="robotac-argus-{}-reader".format(sensor_id),
            daemon=True,
        )
        stderr_reader = threading.Thread(
            target=self._drain_stderr,
            args=(sensor_id, process),
            name="robotac-argus-{}-stderr".format(sensor_id),
            daemon=True,
        )
        reader.start()
        self._threads.append(reader)
        stderr_reader.start()
        self._threads.append(stderr_reader)

    def _next_frame(self, sensor_id: int, timeout: float) -> np.ndarray:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            try:
                return self._queues[sensor_id].get(timeout=0.05)
            except queue.Empty:
                if self._stop.is_set():
                    raise CalibrationError("持续Argus取流已停止")
                if sensor_id in self._errors:
                    detail = self._errors[sensor_id]
                    stderr = self._stderr_tail[sensor_id].decode("utf-8", errors="replace").strip()
                    if stderr:
                        detail = "{}；{}".format(detail, stderr[-1000:])
                    raise CalibrationError(
                        "sensor-id={}持续取流失败：{}".format(sensor_id, detail)
                    )
                if time.monotonic() >= deadline:
                    raise CalibrationError(
                        "sensor-id={}持续取帧超时".format(sensor_id)
                    )

    def start(self):
        with self._lifecycle_lock:
            if self._started:
                return self
            executable = self._which_fn("gst-launch-1.0")
            if not executable:
                raise CalibrationError("系统缺少gst-launch-1.0，无法持续读取IMX219")
            try:
                for sensor_id in (0, 1):
                    self._spawn(executable, sensor_id)
                    self._next_frame(sensor_id, self.startup_timeout)
                self._started = True
                return self
            except BaseException as exc:
                try:
                    self.close()
                except CalibrationError as cleanup_exc:
                    raise CalibrationError(
                        "{}；启动失败后的清理也失败：{}".format(exc, cleanup_exc)
                    ) from exc
                raise

    def read_pair(self, timeout: float = CAPTURE_TIMEOUT_S) -> Tuple[np.ndarray, np.ndarray]:
        if not self._started:
            self.start()
        deadline = time.monotonic() + max(0.0, float(timeout))
        frames = []
        for sensor_id in (0, 1):
            remaining = max(0.01, deadline - time.monotonic())
            frames.append(self._next_frame(sensor_id, remaining))
        return frames[0], frames[1]

    def close(self) -> None:
        # 先通知正在等待首帧的start()，再等待生命周期锁完成资源回收。
        self._stop.set()
        with self._lifecycle_lock:
            cleanup_errors = []
            processes = list(self._processes.items())
            for sensor_id, process in processes:
                try:
                    if process.poll() is None:
                        process.terminate()
                except (OSError, ValueError):
                    pass
            for sensor_id, process in processes:
                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        process.kill()
                        process.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        cleanup_errors.append(
                            "sensor-id={}在kill后仍未退出".format(sensor_id)
                        )
                    except (OSError, ValueError) as exc:
                        cleanup_errors.append(
                            "sensor-id={}强制退出失败：{}".format(sensor_id, exc)
                        )
                except (OSError, ValueError) as exc:
                    cleanup_errors.append(
                        "sensor-id={}等待退出失败：{}".format(sensor_id, exc)
                    )
                for stream_name in ("stdout", "stderr"):
                    stream = getattr(process, stream_name, None)
                    try:
                        if stream is not None:
                            stream.close()
                    except (OSError, ValueError):
                        pass
            for thread in self._threads:
                try:
                    thread.join(timeout=1.0)
                except RuntimeError as exc:
                    cleanup_errors.append(
                        "线程{}无法回收：{}".format(thread.name, exc)
                    )
                    continue
                if thread.is_alive():
                    cleanup_errors.append("线程{}仍在运行".format(thread.name))
            for sensor_id, process in processes:
                try:
                    if process.poll() is None:
                        cleanup_errors.append(
                            "sensor-id={}进程仍在运行".format(sensor_id)
                        )
                except (OSError, ValueError) as exc:
                    cleanup_errors.append(
                        "sensor-id={}状态检查失败：{}".format(sensor_id, exc)
                    )
            self._started = False
            if cleanup_errors:
                raise CalibrationError(
                    "持续Argus进程未完全关闭：{}".format("；".join(cleanup_errors))
                )


CALIBRATION_MATRIX_KEYS = (
    "K1",
    "D1",
    "K2",
    "D2",
    "R",
    "T",
    "R1",
    "R2",
    "P1",
    "P2",
    "Q",
)


def board_object_points(
    board_size: Sequence[int] = BOARD_SIZE,
    square_size_m: float = SQUARE_SIZE_M,
) -> np.ndarray:
    """返回一组以米为单位的平面棋盘内角点坐标。"""

    try:
        columns, rows = (int(board_size[0]), int(board_size[1]))
        square = float(square_size_m)
    except (IndexError, TypeError, ValueError) as exc:
        raise CalibrationError("棋盘内角点和方格尺寸必须有效") from exc
    if columns <= 1 or rows <= 1 or not np.isfinite(square) or square <= 0.0:
        raise CalibrationError("棋盘内角点和方格尺寸必须有效")
    points = np.zeros((1, columns * rows, 3), dtype=np.float32)
    grid = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2).astype(np.float32)
    points[0, :, :2] = grid * square
    return points


def _normalise_board_points(object_points: Any) -> np.ndarray:
    points = np.asarray(object_points, dtype=np.float32)
    if points.ndim == 3 and points.shape[0] == 1:
        points = points[0]
    if points.ndim != 2 or points.shape[0] < 4 or points.shape[1] != 3:
        raise CalibrationError("棋盘三维角点格式无效")
    if not np.isfinite(points).all():
        raise CalibrationError("棋盘三维角点包含非有限数值")
    return np.ascontiguousarray(points, dtype=np.float32)


def _normalise_image_views(points: Sequence[Any], expected_count: int, name: str) -> list:
    views = []
    for view in points:
        array = np.asarray(view, dtype=np.float32).reshape(-1, 1, 2)
        if array.shape[0] != expected_count or not np.isfinite(array).all():
            raise CalibrationError("{}角点格式无效".format(name))
        views.append(np.ascontiguousarray(array, dtype=np.float32))
    return views


def validate_physical_intrinsics(
    left_matrix: Any,
    right_matrix: Any,
    image_size: Sequence[int],
) -> None:
    """拒绝不符合方形像素双目相机基本物理条件的内参。"""

    try:
        width, height = int(image_size[0]), int(image_size[1])
    except (IndexError, TypeError, ValueError) as exc:
        raise CalibrationError("标定分辨率无效") from exc
    for name, candidate in (("左相机", left_matrix), ("右相机", right_matrix)):
        matrix = np.asarray(candidate, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise CalibrationError("{}内参矩阵无效".format(name))
        fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
        cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
        if fx <= 0.0 or fy <= 0.0:
            raise CalibrationError("{}焦距无效".format(name))
        if abs(fx / fy - 1.0) > 0.02:
            raise CalibrationError("{}像素纵横比异常".format(name))
        if not (0.0 <= cx < width and 0.0 <= cy < height):
            raise CalibrationError("{}主点超出图像范围".format(name))
    left_focal = float(np.asarray(left_matrix, dtype=np.float64)[0, 0])
    right_focal = float(np.asarray(right_matrix, dtype=np.float64)[0, 0])
    if abs(left_focal - right_focal) / max(left_focal, right_focal) > 0.02:
        raise CalibrationError("左右相机焦距差异异常")


def calibrate_observations(
    object_points: Any,
    left_points: Sequence[Any],
    right_points: Sequence[Any],
    image_size: Sequence[int] = IMAGE_SIZE,
    cv2_module: Any = None,
    minimum_pairs: int = 15,
) -> Mapping[str, Any]:
    """由对应棋盘角点计算双目内参、相对外参和极线质量。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise CalibrationError("缺少OpenCV，无法执行双目标定") from exc
    try:
        width, height = (int(image_size[0]), int(image_size[1]))
        minimum = int(minimum_pairs)
    except (IndexError, TypeError, ValueError) as exc:
        raise CalibrationError("标定分辨率和最少图像数必须有效") from exc
    if width <= 0 or height <= 0 or minimum < 3:
        raise CalibrationError("标定分辨率和最少图像数必须有效")
    if len(left_points) != len(right_points):
        raise CalibrationError("左右角点组数不一致")
    if len(left_points) < minimum:
        raise CalibrationError("双目标定至少{}组有效图像".format(minimum))

    template = _normalise_board_points(object_points)
    left_views = _normalise_image_views(left_points, len(template), "左相机")
    right_views = _normalise_image_views(right_points, len(template), "右相机")
    object_views = [template.copy() for _ in left_views]
    size = (width, height)
    criteria = (
        int(cv2_module.TERM_CRITERIA_EPS) + int(cv2_module.TERM_CRITERIA_MAX_ITER),
        100,
        1e-6,
    )
    try:
        individual_flags = int(cv2_module.CALIB_FIX_ASPECT_RATIO) | int(
            cv2_module.CALIB_ZERO_TANGENT_DIST
        )
        left_rms, _left_K, _left_D, _left_rvecs, _left_tvecs = (
            cv2_module.calibrateCamera(
                object_views,
                left_views,
                size,
                None,
                None,
                flags=individual_flags,
                criteria=criteria,
            )
        )
        right_rms, _right_K, _right_D, _right_rvecs, _right_tvecs = (
            cv2_module.calibrateCamera(
                object_views,
                right_views,
                size,
                None,
                None,
                flags=individual_flags,
                criteria=criteria,
            )
        )
        K1 = cv2_module.initCameraMatrix2D(
            object_views, left_views, size, aspectRatio=1.0
        )
        K2 = cv2_module.initCameraMatrix2D(
            object_views, right_views, size, aspectRatio=1.0
        )
        D1 = np.zeros((5, 1), dtype=np.float64)
        D2 = np.zeros((5, 1), dtype=np.float64)
        stereo_flags = (
            int(cv2_module.CALIB_USE_INTRINSIC_GUESS)
            | int(cv2_module.CALIB_FIX_ASPECT_RATIO)
            | int(cv2_module.CALIB_SAME_FOCAL_LENGTH)
            | int(cv2_module.CALIB_ZERO_TANGENT_DIST)
        )
        stereo_rms, K1, D1, K2, D2, R, T, E, F = cv2_module.stereoCalibrate(
            object_views,
            left_views,
            right_views,
            K1,
            D1,
            K2,
            D2,
            size,
            criteria=criteria,
            flags=stereo_flags,
        )
        validate_physical_intrinsics(K1, K2, size)
        R1, R2, P1, P2, Q, _left_roi, _right_roi = cv2_module.stereoRectify(
            K1,
            D1,
            K2,
            D2,
            size,
            R,
            T,
            flags=int(getattr(cv2_module, "CALIB_ZERO_DISPARITY", 0)),
            alpha=0,
        )
        vertical_errors = []
        for left, right in zip(left_views, right_views):
            left_rectified = cv2_module.undistortPoints(left, K1, D1, R=R1, P=P1)
            right_rectified = cv2_module.undistortPoints(right, K2, D2, R=R2, P=P2)
            vertical_errors.extend(
                np.abs(left_rectified[:, 0, 1] - right_rectified[:, 0, 1]).tolist()
            )
    except Exception as exc:
        raise CalibrationError("OpenCV双目标定失败：{}".format(exc)) from exc

    scalar_values = np.asarray(
        [left_rms, right_rms, stereo_rms, *vertical_errors], dtype=np.float64
    )
    if scalar_values.size <= 3 or not np.isfinite(scalar_values).all():
        raise CalibrationError("双目标定产生非有限结果")
    matrices = {
        "K1": np.asarray(K1, dtype=np.float64),
        "D1": np.asarray(D1, dtype=np.float64),
        "K2": np.asarray(K2, dtype=np.float64),
        "D2": np.asarray(D2, dtype=np.float64),
        "R": np.asarray(R, dtype=np.float64),
        "T": np.asarray(T, dtype=np.float64),
        "E": np.asarray(E, dtype=np.float64),
        "F": np.asarray(F, dtype=np.float64),
        "R1": np.asarray(R1, dtype=np.float64),
        "R2": np.asarray(R2, dtype=np.float64),
        "P1": np.asarray(P1, dtype=np.float64),
        "P2": np.asarray(P2, dtype=np.float64),
        "Q": np.asarray(Q, dtype=np.float64),
    }
    if any(not np.isfinite(matrix).all() for matrix in matrices.values()):
        raise CalibrationError("双目标定矩阵包含非有限结果")
    return {
        **matrices,
        "pair_count": len(left_views),
        "image_width": width,
        "image_height": height,
        "left_rms_px": float(left_rms),
        "right_rms_px": float(right_rms),
        "stereo_rms_px": float(stereo_rms),
        "epipolar_median_px": float(np.median(vertical_errors)),
        "epipolar_p95_px": float(np.percentile(vertical_errors, 95.0)),
        "calibration_model": "joint_square_pixel_same_focal_zero_tangent",
    }


def detect_corners(
    frame: Any,
    board_size: Sequence[int] = BOARD_SIZE,
    cv2_module: Any = None,
):
    """检测完整棋盘内角点；未检测到时返回None。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise CalibrationError("缺少OpenCV，无法检测棋盘角点") from exc
    values = np.asarray(frame)
    if values.ndim != 3 or values.shape[0] <= 0 or values.shape[1] <= 0 or values.shape[2] != 3:
        raise CalibrationError("棋盘图像必须是有效BGR画面")
    try:
        size = (int(board_size[0]), int(board_size[1]))
    except (IndexError, TypeError, ValueError) as exc:
        raise CalibrationError("棋盘内角点参数无效") from exc
    if size[0] <= 1 or size[1] <= 1:
        raise CalibrationError("棋盘内角点参数无效")
    gray = cv2_module.cvtColor(np.ascontiguousarray(values), cv2_module.COLOR_BGR2GRAY)
    try:
        sb_detector = getattr(cv2_module, "findChessboardCornersSB", None)
        if callable(sb_detector):
            flags = int(getattr(cv2_module, "CALIB_CB_NORMALIZE_IMAGE", 0)) | int(
                getattr(cv2_module, "CALIB_CB_EXHAUSTIVE", 0)
            )
            found, corners = sb_detector(gray, size, flags=flags)
        else:
            flags = int(getattr(cv2_module, "CALIB_CB_ADAPTIVE_THRESH", 0)) | int(
                getattr(cv2_module, "CALIB_CB_NORMALIZE_IMAGE", 0)
            )
            found, corners = cv2_module.findChessboardCorners(gray, size, flags)
            if found:
                criteria = (
                    int(cv2_module.TERM_CRITERIA_EPS)
                    + int(cv2_module.TERM_CRITERIA_MAX_ITER),
                    30,
                    0.001,
                )
                corners = cv2_module.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    except Exception as exc:
        raise CalibrationError("棋盘角点检测失败：{}".format(exc)) from exc
    if not found or corners is None:
        return None
    result = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    if result.shape[0] != size[0] * size[1] or not np.isfinite(result).all():
        return None
    return np.ascontiguousarray(result)


def _plain_yaml_value(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _plain_yaml_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_yaml_value(item) for item in value]
    return value


def save_yaml(path: Path, payload: Mapping[str, Any]) -> Path:
    """把包含NumPy矩阵的记录原子写成UTF-8 YAML。"""

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - declared ROS dependency.
        raise CalibrationError("缺少PyYAML，无法保存标定文件") from exc
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(".{}.{}.tmp".format(destination.name, os.getpid()))
    try:
        text = yaml.safe_dump(
            _plain_yaml_value(dict(payload)),
            allow_unicode=True,
            sort_keys=False,
        )
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return destination


def load_calibration(path: Path) -> dict:
    """读取并验证一份合格的双目标定YAML。"""

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - declared ROS dependency.
        raise CalibrationError("缺少PyYAML，无法读取标定文件") from exc
    source = Path(path)
    try:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise CalibrationError("无法读取标定文件{}：{}".format(source, exc)) from exc
    if not isinstance(payload, dict) or payload.get("status") != "pass":
        raise CalibrationError("标定文件不是合格结果：{}".format(source))
    result = dict(payload)
    for key in CALIBRATION_MATRIX_KEYS:
        if key not in result:
            raise CalibrationError("标定文件缺少矩阵{}".format(key))
        try:
            matrix = np.asarray(result[key], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CalibrationError("标定矩阵{}格式无效".format(key)) from exc
        if matrix.size == 0 or not np.isfinite(matrix).all():
            raise CalibrationError("标定矩阵{}格式无效".format(key))
        result[key] = matrix
    try:
        width = int(result["image_width"])
        height = int(result["image_height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError("标定文件缺少有效分辨率") from exc
    if width <= 0 or height <= 0:
        raise CalibrationError("标定文件缺少有效分辨率")
    result["image_width"] = width
    result["image_height"] = height
    return result


def rectify_pair(
    left_frame: Any,
    right_frame: Any,
    calibration: Mapping[str, Any],
    cv2_module: Any = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """以标定矩阵校正一组严格同分辨率的左右BGR画面。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise CalibrationError("缺少OpenCV，无法校正双目图像") from exc
    try:
        width = int(calibration["image_width"])
        height = int(calibration["image_height"])
        matrices = {
            key: np.asarray(calibration[key], dtype=np.float64)
            for key in ("K1", "D1", "K2", "D2", "R1", "R2", "P1", "P2")
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError("校正参数不完整") from exc
    left = np.asarray(left_frame)
    right = np.asarray(right_frame)
    expected_shape = (height, width, 3)
    if left.shape != expected_shape or right.shape != expected_shape:
        raise CalibrationError(
            "图像分辨率必须为{}x{}且为BGR三通道".format(width, height)
        )
    size = (width, height)
    try:
        left_maps = cv2_module.initUndistortRectifyMap(
            matrices["K1"],
            matrices["D1"],
            matrices["R1"],
            matrices["P1"],
            size,
            cv2_module.CV_32FC1,
        )
        right_maps = cv2_module.initUndistortRectifyMap(
            matrices["K2"],
            matrices["D2"],
            matrices["R2"],
            matrices["P2"],
            size,
            cv2_module.CV_32FC1,
        )
        left_rectified = cv2_module.remap(
            left, left_maps[0], left_maps[1], cv2_module.INTER_LINEAR
        )
        right_rectified = cv2_module.remap(
            right, right_maps[0], right_maps[1], cv2_module.INTER_LINEAR
        )
    except Exception as exc:
        raise CalibrationError("双目图像校正失败：{}".format(exc)) from exc
    return left_rectified, right_rectified


def measure_checkerboard_3d(
    left_corners: Any,
    right_corners: Any,
    calibration: Mapping[str, Any],
    board_size: Sequence[int] = BOARD_SIZE,
    square_size_m: float = SQUARE_SIZE_M,
    cv2_module: Any = None,
) -> dict:
    """三角化一对棋盘角点，并用已知方格边长检查三维尺度。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise CalibrationError("缺少OpenCV，无法进行双目三维测量") from exc
    try:
        columns = int(board_size[0])
        rows = int(board_size[1])
        square = float(square_size_m)
    except (IndexError, TypeError, ValueError) as exc:
        raise CalibrationError("三维测量棋盘参数无效") from exc
    if columns <= 1 or rows <= 1 or not np.isfinite(square) or square <= 0.0:
        raise CalibrationError("三维测量棋盘参数无效")

    expected_count = columns * rows
    try:
        left = np.asarray(left_corners, dtype=np.float64).reshape(-1, 1, 2)
        right = np.asarray(right_corners, dtype=np.float64).reshape(-1, 1, 2)
        matrices = {
            key: np.asarray(calibration[key], dtype=np.float64)
            for key in ("K1", "D1", "K2", "D2", "R1", "R2", "P1", "P2")
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError("三维测量角点或标定参数无效") from exc
    if left.shape[0] != expected_count or right.shape[0] != expected_count:
        raise CalibrationError("左右图必须各包含{}个完整棋盘角点".format(expected_count))
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise CalibrationError("三维测量角点包含非有限数值")
    if matrices["P1"].shape != (3, 4) or matrices["P2"].shape != (3, 4):
        raise CalibrationError("双目投影矩阵必须为3x4")
    if any(not matrix.size or not np.isfinite(matrix).all() for matrix in matrices.values()):
        raise CalibrationError("三维测量标定矩阵无效")

    try:
        left_rectified = cv2_module.undistortPoints(
            left,
            matrices["K1"],
            matrices["D1"],
            R=matrices["R1"],
            P=matrices["P1"],
        )
        right_rectified = cv2_module.undistortPoints(
            right,
            matrices["K2"],
            matrices["D2"],
            R=matrices["R2"],
            P=matrices["P2"],
        )
        homogeneous = cv2_module.triangulatePoints(
            matrices["P1"],
            matrices["P2"],
            np.asarray(left_rectified).reshape(-1, 2).T,
            np.asarray(right_rectified).reshape(-1, 2).T,
        )
    except Exception as exc:
        raise CalibrationError("双目角点校正或三角化失败：{}".format(exc)) from exc

    homogeneous = np.asarray(homogeneous, dtype=np.float64)
    if homogeneous.shape != (4, expected_count):
        raise CalibrationError("双目三角化结果数量无效")
    weights = homogeneous[3]
    if not np.isfinite(homogeneous).all() or np.any(np.abs(weights) < 1e-12):
        raise CalibrationError("双目三角化产生无效齐次坐标")
    points = (homogeneous[:3] / weights).T
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0.0):
        raise CalibrationError("双目三角化深度无效，请检查左右相机顺序和标定文件")

    grid = points.reshape(rows, columns, 3)
    horizontal = np.linalg.norm(grid[:, 1:, :] - grid[:, :-1, :], axis=2).reshape(-1)
    vertical = np.linalg.norm(grid[1:, :, :] - grid[:-1, :, :], axis=2).reshape(-1)
    edge_lengths = np.concatenate((horizontal, vertical))
    median_square = float(np.median(edge_lengths))
    scale_error = abs(median_square - square) / square * 100.0
    vertical_errors = np.abs(
        np.asarray(left_rectified).reshape(-1, 2)[:, 1]
        - np.asarray(right_rectified).reshape(-1, 2)[:, 1]
    )
    center = np.median(points, axis=0)
    epipolar_median = float(np.median(vertical_errors))
    epipolar_p95 = float(np.percentile(vertical_errors, 95.0))
    passed = (
        scale_error <= MAX_DEPTH_SCALE_ERROR_PCT
        and epipolar_p95 <= MAX_DEPTH_EPIPOLAR_P95_PX
    )
    return {
        "status": "pass" if passed else "fail",
        "point_count": expected_count,
        "center_x_m": float(center[0]),
        "center_y_m": float(center[1]),
        "center_z_m": float(center[2]),
        "median_square_m": median_square,
        "scale_error_pct": float(scale_error),
        "epipolar_median_px": epipolar_median,
        "epipolar_p95_px": epipolar_p95,
    }


def capture_oriented_pair(
    capture_fn: Any,
    orient_fn: Any,
    width: int = IMAGE_SIZE[0],
    height: int = IMAGE_SIZE[1],
    requested_frames: int = CAPTURE_FRAMES,
    timeout: float = CAPTURE_TIMEOUT_S,
) -> Tuple[np.ndarray, np.ndarray]:
    """固定按sensor0左、sensor1右先后采集并执行安装方向校正。"""

    try:
        width_value = int(width)
        height_value = int(height)
        frame_count = int(requested_frames)
        timeout_value = float(timeout)
    except (TypeError, ValueError) as exc:
        raise CalibrationError("双目采集参数无效") from exc
    if width_value <= 0 or height_value <= 0 or frame_count <= 0 or timeout_value <= 0.0:
        raise CalibrationError("双目采集参数无效")
    results = []
    for sensor_id, candidate_id in (
        (0, "imx219_sensor0"),
        (1, "imx219_sensor1"),
    ):
        try:
            frames = capture_fn(
                sensor_id,
                requested_frames=frame_count,
                timeout=timeout_value,
                width=width_value,
                height=height_value,
            )
        except Exception as exc:
            raise CalibrationError(
                "{}取帧失败：{}".format("左相机" if sensor_id == 0 else "右相机", exc)
            ) from exc
        if not frames:
            raise CalibrationError(
                "{}没有返回画面".format("左相机" if sensor_id == 0 else "右相机")
            )
        try:
            corrected = np.asarray(orient_fn(candidate_id, frames[-1]))
        except Exception as exc:
            raise CalibrationError("{}方向校正失败：{}".format(candidate_id, exc)) from exc
        if corrected.shape != (height_value, width_value, 3):
            raise CalibrationError(
                "{}画面必须为{}x{}x3，实际为{}".format(
                    candidate_id, width_value, height_value, corrected.shape
                )
            )
        results.append(np.ascontiguousarray(corrected, dtype=np.uint8))
    return results[0], results[1]


def save_accepted_pair(
    dataset_dir: Path,
    index: int,
    left_frame: Any,
    right_frame: Any,
    board_size: Sequence[int] = BOARD_SIZE,
    cv2_module: Any = None,
    detector: Any = detect_corners,
):
    """两侧均检测到完整角点时，原子保存原图和带角点预览。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise CalibrationError("缺少OpenCV，无法保存标定图像") from exc
    left = np.asarray(left_frame)
    right = np.asarray(right_frame)
    if left.ndim != 3 or right.ndim != 3 or left.shape != right.shape or left.shape[2] != 3:
        raise CalibrationError("左右标定画面尺寸或通道不一致")
    try:
        pair_index = int(index)
    except (TypeError, ValueError) as exc:
        raise CalibrationError("图像对编号无效") from exc
    if pair_index <= 0:
        raise CalibrationError("图像对编号无效")
    left_corners = detector(left_frame, board_size, cv2_module)
    right_corners = detector(right_frame, board_size, cv2_module)
    if left_corners is None or right_corners is None:
        return None

    directory = Path(dataset_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = "{:03d}".format(pair_index)
    names = {
        "left": "left_{}.png".format(stem),
        "right": "right_{}.png".format(stem),
        "preview": "preview_{}.jpg".format(stem),
    }
    destinations = {key: directory / name for key, name in names.items()}
    temporaries = {
        "left": directory / ".left_{}.{}.tmp.png".format(stem, os.getpid()),
        "right": directory / ".right_{}.{}.tmp.png".format(stem, os.getpid()),
        "preview": directory / ".preview_{}.{}.tmp.jpg".format(stem, os.getpid()),
    }
    left_preview = np.ascontiguousarray(left.copy())
    right_preview = np.ascontiguousarray(right.copy())
    cv2_module.drawChessboardCorners(left_preview, tuple(board_size), left_corners, True)
    cv2_module.drawChessboardCorners(right_preview, tuple(board_size), right_corners, True)
    preview = np.hstack((left_preview, right_preview))
    try:
        images = {"left": left, "right": right, "preview": preview}
        for key in ("left", "right", "preview"):
            if not cv2_module.imwrite(str(temporaries[key]), images[key]):
                raise CalibrationError("无法保存{}".format(destinations[key]))
        for key in ("left", "right", "preview"):
            temporaries[key].replace(destinations[key])
    except Exception as exc:
        if isinstance(exc, CalibrationError):
            raise
        raise CalibrationError("保存双目标定图像失败：{}".format(exc)) from exc
    finally:
        for temporary in temporaries.values():
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
    return names


def build_live_preview(
    left_frame: Any,
    right_frame: Any,
    pair_index: int,
    target_pairs: int,
    board_size: Sequence[int] = BOARD_SIZE,
    cv2_module: Any = None,
) -> Tuple[np.ndarray, bool]:
    """生成左右并排、带角点和按键提示的实时采集画面。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise CalibrationError("缺少OpenCV，无法显示双目预览") from exc
    left = np.asarray(left_frame)
    right = np.asarray(right_frame)
    if left.ndim != 3 or right.ndim != 3 or left.shape != right.shape or left.shape[2] != 3:
        raise CalibrationError("左右预览画面尺寸或通道不一致")

    left_preview = np.ascontiguousarray(left.copy())
    right_preview = np.ascontiguousarray(right.copy())
    left_corners = detect_corners(left, board_size, cv2_module)
    right_corners = detect_corners(right, board_size, cv2_module)
    if left_corners is not None:
        cv2_module.drawChessboardCorners(
            left_preview, tuple(board_size), left_corners, True
        )
    if right_corners is not None:
        cv2_module.drawChessboardCorners(
            right_preview, tuple(board_size), right_corners, True
        )

    ready = left_corners is not None and right_corners is not None
    labels = (
        "LEFT sensor0: {}".format("OK" if left_corners is not None else "NO BOARD"),
        "RIGHT sensor1: {}".format("OK" if right_corners is not None else "NO BOARD"),
    )
    colours = (
        (0, 255, 0) if left_corners is not None else (0, 0, 255),
        (0, 255, 0) if right_corners is not None else (0, 0, 255),
    )
    for panel, label, colour in zip(
        (left_preview, right_preview), labels, colours
    ):
        cv2_module.rectangle(panel, (0, 0), (panel.shape[1] - 1, 38), (0, 0, 0), -1)
        cv2_module.putText(
            panel,
            label,
            (8, 27),
            cv2_module.FONT_HERSHEY_SIMPLEX,
            0.65,
            colour,
            2,
            cv2_module.LINE_AA,
        )

    preview = np.hstack((left_preview, right_preview))
    status = "READY - press S to save" if ready else "MOVE BOARD - both sides must be OK"
    footer = "PAIR {}/{} | {} | Q quit | hold board still".format(
        int(pair_index), int(target_pairs), status
    )
    cv2_module.rectangle(
        preview,
        (0, preview.shape[0] - 38),
        (preview.shape[1] - 1, preview.shape[0] - 1),
        (0, 0, 0),
        -1,
    )
    cv2_module.putText(
        preview,
        footer,
        (8, preview.shape[0] - 11),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 0) if ready else (0, 165, 255),
        2,
        cv2_module.LINE_AA,
    )
    return np.ascontiguousarray(preview), ready


def poll_terminal_key(stream: Any = None, select_fn: Any = None) -> int:
    """非阻塞读取SSH终端的一行，未输入时返回-1。"""

    terminal = sys.stdin if stream is None else stream
    if select_fn is None:
        try:
            import select
        except ImportError:  # pragma: no cover - robot runs Linux.
            return -1
        select_fn = select.select
    try:
        readable, _writable, _exceptional = select_fn([terminal], [], [], 0)
    except (OSError, TypeError, ValueError):
        return -1
    if not readable:
        return -1
    try:
        answer = terminal.readline()
    except (OSError, UnicodeError):
        return -1
    text = str(answer).strip()
    return ord(text[0]) if text else -1


def build_waiting_preview(
    pair_index: int,
    target_pairs: int,
    cv2_module: Any,
) -> np.ndarray:
    """在后台尚未送达新画面时保持图形窗口持续响应。"""

    width, height = IMAGE_SIZE
    preview = np.zeros((height, width * 2, 3), dtype=np.uint8)
    cv2_module.putText(
        preview,
        "Waiting for sensor0 and sensor1...",
        (55, height // 2 - 10),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2_module.LINE_AA,
    )
    cv2_module.putText(
        preview,
        "PAIR {}/{} | Q quit | keep board still".format(
            int(pair_index), int(target_pairs)
        ),
        (55, height // 2 + 35),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2_module.LINE_AA,
    )
    return preview


def capture_pairs_in_background(
    capture_pair_fn: Any,
    output_queue: Any,
    stop_event: Any,
) -> None:
    """串行采集左右图，只在单元素队列中保留最新结果。"""

    while not stop_event.is_set():
        try:
            payload = ("pair", capture_pair_fn())
        except BaseException as exc:  # Delivered to and raised by the main thread.
            payload = ("error", exc)
        if stop_event.is_set():
            return
        while not stop_event.is_set():
            try:
                output_queue.put(payload, timeout=0.05)
                break
            except queue.Full:
                continue
        if payload[0] == "error":
            return


def load_identify() -> Any:
    """按文件路径加载现有相机驱动，复用已验证的Argus采集和方向校正。"""

    script = Path(__file__).with_name("identify.py")
    module_name = "robotac_camera_identify_stereo_{}".format(uuid.uuid4().hex)
    spec = importlib.util.spec_from_file_location(module_name, script)
    if spec is None or spec.loader is None:
        raise CalibrationError("无法加载现有相机驱动：{}".format(script))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise CalibrationError("无法加载现有相机驱动：{}".format(exc)) from exc
    finally:
        sys.modules.pop(module_name, None)
    return module


def _timestamp(now: datetime) -> str:
    return now.strftime("%Y%m%dT%H%M%S%f")


def load_dataset(dataset_dir: Path) -> dict:
    """读取并验证采集目录中的dataset.yaml。"""

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - declared ROS dependency.
        raise CalibrationError("缺少PyYAML，无法读取采集记录") from exc
    directory = Path(dataset_dir)
    path = directory / "dataset.yaml" if directory.is_dir() else directory
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise CalibrationError("无法读取采集记录{}：{}".format(path, exc)) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("pairs"), list):
        raise CalibrationError("采集记录格式无效：{}".format(path))
    try:
        width = int(payload["image_width"])
        height = int(payload["image_height"])
        corners = [int(value) for value in payload["board_inner_corners"]]
        square = float(payload["square_size_m"])
        head_j11 = float(payload["head_j11_deg"])
        head_j12 = float(payload["head_j12_deg"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError("采集记录缺少棋盘、分辨率或视觉头部参数") from exc
    if not np.isfinite([square, head_j11, head_j12]).all():
        raise CalibrationError("采集记录包含非有限棋盘或视觉头部参数")
    if width <= 0 or height <= 0 or corners != list(BOARD_SIZE) or square <= 0.0:
        raise CalibrationError("采集记录棋盘或分辨率参数无效")
    payload["image_width"] = width
    payload["image_height"] = height
    payload["board_inner_corners"] = corners
    payload["square_size_m"] = square
    payload["head_j11_deg"] = head_j11
    payload["head_j12_deg"] = head_j12
    payload["dataset_dir"] = str(path.parent)
    return payload


def resolve_dataset_image_path(dataset_root: Path, value: Any, label: str) -> Path:
    """把图像文件名限制在对应采集目录内。"""

    root = Path(dataset_root).resolve()
    candidate = Path(str(value))
    if candidate.is_absolute():
        raise CalibrationError("{}必须位于数据集目录内".format(label))
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise CalibrationError("{}必须位于数据集目录内".format(label)) from exc
    return resolved


def capture_dataset(
    record_dir: Path = DEFAULT_RECORD_DIR,
    target_pairs: int = DEFAULT_TARGET_PAIRS,
    input_fn: Any = input,
    capture_pair_fn: Any = None,
    pair_saver: Any = save_accepted_pair,
    now_fn: Any = datetime.now,
    print_fn: Any = print,
    cv2_module: Any = None,
) -> Path:
    """交互采集不覆盖历史的双目棋盘图像集。"""

    try:
        target = int(target_pairs)
    except (TypeError, ValueError) as exc:
        raise CalibrationError("目标图像对数量必须为正整数") from exc
    if target <= 0:
        raise CalibrationError("目标图像对数量必须为正整数")
    root = Path(record_dir)
    root.mkdir(parents=True, exist_ok=True)
    created = now_fn()
    dataset_dir = root / "capture_{}".format(_timestamp(created))
    try:
        dataset_dir.mkdir()
    except FileExistsError as exc:
        raise CalibrationError("采集目录已存在，请重新运行：{}".format(dataset_dir)) from exc

    live_preview = bool(os.environ.get("DISPLAY"))
    if live_preview and cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise CalibrationError("缺少OpenCV，无法显示双目预览") from exc

    persistent_stream = None
    if capture_pair_fn is None:
        if live_preview:
            persistent_stream = PersistentArgusPair()

            def capture_pair_fn():
                return persistent_stream.read_pair(timeout=CAPTURE_TIMEOUT_S)

        else:
            identify = load_identify()

            def capture_pair_fn():
                return capture_oriented_pair(
                    identify.capture_argus_frames,
                    identify.correct_frame_orientation,
                    requested_frames=CAPTURE_FRAMES,
                )

    metadata = {
        "version": 1,
        "status": "partial",
        "created_at": created.isoformat(),
        "image_width": IMAGE_SIZE[0],
        "image_height": IMAGE_SIZE[1],
        "board_inner_corners": list(BOARD_SIZE),
        "square_size_m": SQUARE_SIZE_M,
        "head_j11_deg": HEAD_J11_DEG,
        "head_j12_deg": HEAD_J12_DEG,
        "target_pairs": target,
        "pairs": [],
    }
    metadata_path = dataset_dir / "dataset.yaml"
    save_yaml(metadata_path, metadata)
    print_fn("双目标定数据集：{}".format(dataset_dir))
    if live_preview:
        print_fn("目标：{}组；机器人屏幕实时刷新左右画面。".format(target))
        print_fn("左右均显示OK时按s保存，按q结束；移动标定板后等待画面刷新。")
        print_fn("SSH操作：在当前终端输入s或q后按Enter；机器人窗口聚焦时可直接按键。")
        print_fn("提示：两路Argus持续取流，移动或保存时请保持标定板静止。")
    else:
        print_fn("目标：{}组；每组按Enter后标定板保持静止约2到3秒。".format(target))
    try:
        if live_preview:
            result_queue = queue.Queue(maxsize=1)
            stop_event = threading.Event()
            capture_thread = None
            try:
                capture_thread = threading.Thread(
                    target=capture_pairs_in_background,
                    args=(capture_pair_fn, result_queue, stop_event),
                    name="robotac-stereo-capture",
                    daemon=True,
                )
                capture_thread.start()
                current_pair = None
                ready = False
                save_requested = False
                preview = build_waiting_preview(1, target, cv2_module)
                while len(metadata["pairs"]) < target:
                    next_index = len(metadata["pairs"]) + 1
                    if save_requested and current_pair is not None:
                        left, right = current_pair
                        if not ready:
                            print_fn("[WARN] 左右画面未同时检测到11x8完整内角点，本组不计数")
                        else:
                            saved = pair_saver(
                                dataset_dir,
                                next_index,
                                left,
                                right,
                                board_size=BOARD_SIZE,
                                cv2_module=cv2_module,
                            )
                            if saved is None:
                                print_fn("[WARN] 左右画面未同时检测到11x8完整内角点，本组不计数")
                            else:
                                metadata["pairs"].append(saved)
                                save_yaml(metadata_path, metadata)
                                print_fn("[PASS] 已接受第{}/{}组".format(next_index, target))
                        save_requested = False
                        current_pair = None
                        ready = False
                        preview = build_waiting_preview(
                            len(metadata["pairs"]) + 1, target, cv2_module
                        )
                        continue

                    try:
                        kind, payload = result_queue.get(
                            timeout=0.01 if current_pair is None else 0.0
                        )
                    except queue.Empty:
                        pass
                    else:
                        if kind == "error":
                            raise payload
                        left, right = payload
                        current_pair = (left, right)
                        preview, ready = build_live_preview(
                            left,
                            right,
                            next_index,
                            target,
                            board_size=BOARD_SIZE,
                            cv2_module=cv2_module,
                        )
                    cv2_module.imshow("ROBOTAC Stereo Capture", preview)
                    window_key = int(cv2_module.waitKey(30)) & 0xFF
                    terminal_key = poll_terminal_key()
                    key = terminal_key if terminal_key >= 0 else window_key
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    if key in (ord("s"), ord("S")):
                        save_requested = True
            finally:
                stop_event.set()
                cleanup_errors = []
                if persistent_stream is not None:
                    try:
                        persistent_stream.close()
                    except Exception as exc:
                        cleanup_errors.append("关闭Argus失败：{}".format(exc))
                if capture_thread is not None:
                    try:
                        capture_thread.join(timeout=1.0)
                        if capture_thread.is_alive():
                            cleanup_errors.append("采集线程仍在运行")
                    except RuntimeError as exc:
                        cleanup_errors.append("采集线程无法回收：{}".format(exc))
                try:
                    cv2_module.destroyAllWindows()
                except Exception as exc:
                    cleanup_errors.append("关闭预览窗口失败：{}".format(exc))
                if cleanup_errors:
                    raise CalibrationError(
                        "实时预览未完全清理：{}".format("；".join(cleanup_errors))
                    )
        else:
            while len(metadata["pairs"]) < target:
                next_index = len(metadata["pairs"]) + 1
                answer = str(
                    input_fn(
                        "摆好第{}/{}组，保持完整可见；按Enter采集，输入q结束：".format(
                            next_index, target
                        )
                    )
                ).strip().lower()
                if answer == "q":
                    break
                if answer:
                    print_fn("[WARN] 请输入Enter采集或输入q结束")
                    continue
                left, right = capture_pair_fn()
                saved = pair_saver(
                    dataset_dir,
                    next_index,
                    left,
                    right,
                    board_size=BOARD_SIZE,
                    cv2_module=cv2_module,
                )
                if saved is None:
                    print_fn("[WARN] 左右画面未同时检测到11x8完整内角点，本组不计数")
                    continue
                metadata["pairs"].append(saved)
                save_yaml(metadata_path, metadata)
                print_fn("[PASS] 已接受第{}/{}组".format(next_index, target))
    except (EOFError, KeyboardInterrupt):
        print_fn("[WARN] 操作员中断采集")
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = "{}: {}".format(type(exc).__name__, exc)
        save_yaml(metadata_path, metadata)
        if isinstance(exc, CalibrationError):
            raise
        raise CalibrationError("双目采集失败：{}".format(exc)) from exc
    metadata["status"] = "complete" if len(metadata["pairs"]) >= target else "partial"
    metadata["pair_count"] = len(metadata["pairs"])
    save_yaml(metadata_path, metadata)
    print_fn("采集结束：有效图像对={}/{}，记录={}".format(len(metadata["pairs"]), target, dataset_dir))
    return dataset_dir


def find_latest_dataset(record_dir: Path = DEFAULT_RECORD_DIR) -> Path:
    """返回记录根目录下时间戳最新且可读取的数据集。"""

    root = Path(record_dir)
    candidates = sorted(
        (path.parent for path in root.glob("capture_*/dataset.yaml") if path.is_file()),
        reverse=True,
    )
    for candidate in candidates:
        try:
            load_dataset(candidate)
            return candidate
        except CalibrationError:
            continue
    raise CalibrationError("没有找到双目标定采集数据：{}".format(root))


def calibration_quality_passed(result: Mapping[str, Any]) -> bool:
    """按固定像素门限判断双目标定是否可进入后续验证。"""

    try:
        stereo_rms = float(result["stereo_rms_px"])
        median = float(result["epipolar_median_px"])
        p95 = float(result["epipolar_p95_px"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError("标定结果缺少质量指标") from exc
    values = np.asarray([stereo_rms, median, p95], dtype=np.float64)
    if not np.isfinite(values).all():
        raise CalibrationError("标定质量指标包含非有限数值")
    return (
        stereo_rms <= MAX_STEREO_RMS_PX
        and median <= MAX_EPIPOLAR_MEDIAN_PX
        and p95 <= MAX_EPIPOLAR_P95_PX
    )


def calibrate_dataset(
    dataset_dir: Any,
    record_dir: Path = DEFAULT_RECORD_DIR,
    cv2_module: Any = None,
    image_reader: Any = None,
    detector: Any = detect_corners,
    calibrator: Any = calibrate_observations,
    now_fn: Any = datetime.now,
) -> Tuple[Path, dict]:
    """合并一个或多个数据集，生成带质量状态的双目标定YAML。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise CalibrationError("缺少OpenCV，无法执行双目标定") from exc
    if image_reader is None:
        image_reader = lambda path: cv2_module.imread(str(path), cv2_module.IMREAD_COLOR)
    if isinstance(dataset_dir, (str, bytes, os.PathLike)):
        dataset_paths = [Path(dataset_dir)]
    else:
        try:
            dataset_paths = [Path(path) for path in dataset_dir]
        except (TypeError, ValueError) as exc:
            raise CalibrationError("标定数据集路径无效") from exc
    if not dataset_paths:
        raise CalibrationError("至少需要一个标定数据集")
    metadatas = []
    dataset_records = []
    seen_records = set()
    for path in dataset_paths:
        record = (path / "dataset.yaml" if path.is_dir() else path).resolve()
        record_key = os.path.normcase(str(record))
        if record_key in seen_records:
            raise CalibrationError("不能重复输入同一标定数据集：{}".format(record))
        seen_records.add(record_key)
        metadatas.append(load_dataset(path))
        dataset_records.append(record)
    metadata = metadatas[0]
    try:
        recorded_j11 = float(metadata["head_j11_deg"])
        recorded_j12 = float(metadata["head_j12_deg"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError("采集记录缺少视觉头部角度") from exc
    if abs(recorded_j11 - HEAD_J11_DEG) > 0.01 or abs(recorded_j12 - HEAD_J12_DEG) > 0.01:
        raise CalibrationError(
            "采集记录视觉头部角度必须为J11={:.2f}°、J12={:.1f}°".format(
                HEAD_J11_DEG, HEAD_J12_DEG
            )
        )
    board_size = tuple(metadata["board_inner_corners"])
    image_size = (metadata["image_width"], metadata["image_height"])
    square_size = float(metadata["square_size_m"])
    for index, candidate in enumerate(metadatas[1:], start=2):
        try:
            candidate_j11 = float(candidate["head_j11_deg"])
            candidate_j12 = float(candidate["head_j12_deg"])
            candidate_board = tuple(candidate["board_inner_corners"])
            candidate_image = (
                int(candidate["image_width"]),
                int(candidate["image_height"]),
            )
            candidate_square = float(candidate["square_size_m"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationError("第{}批采集记录参数无效".format(index)) from exc
        if (
            abs(candidate_j11 - recorded_j11) > 0.01
            or abs(candidate_j12 - recorded_j12) > 0.01
        ):
            raise CalibrationError("多个数据集的视觉头部角度不一致")
        if (
            candidate_board != board_size
            or candidate_image != image_size
            or abs(candidate_square - square_size) > 1e-9
        ):
            raise CalibrationError("多个数据集的棋盘或分辨率参数不一致")
    pair_total = sum(len(candidate["pairs"]) for candidate in metadatas)
    if pair_total < MINIMUM_CALIBRATION_PAIRS:
        raise CalibrationError(
            "双目标定至少{}组有效图像，当前{}组".format(
                MINIMUM_CALIBRATION_PAIRS, pair_total
            )
        )
    expected_shape = (image_size[1], image_size[0], 3)
    left_views = []
    right_views = []
    dataset_roots = [record.parent for record in dataset_records]
    for dataset_index, (root, candidate) in enumerate(
        zip(dataset_roots, metadatas), start=1
    ):
        for pair_index, pair in enumerate(candidate["pairs"], start=1):
            label = "第{}批第{}组".format(dataset_index, pair_index)
            if not isinstance(pair, dict) or "left" not in pair or "right" not in pair:
                raise CalibrationError("{}左右文件名无效".format(label))
            left_path = resolve_dataset_image_path(root, pair["left"], label + "左图")
            right_path = resolve_dataset_image_path(root, pair["right"], label + "右图")
            left = image_reader(left_path)
            right = image_reader(right_path)
            if left is None or right is None:
                raise CalibrationError("{}图像无法读取".format(label))
            if (
                np.asarray(left).shape != expected_shape
                or np.asarray(right).shape != expected_shape
            ):
                raise CalibrationError(
                    "{}图像分辨率不是{}x{}".format(
                        label, image_size[0], image_size[1]
                    )
                )
            left_corners = detector(left, board_size, cv2_module)
            right_corners = detector(right, board_size, cv2_module)
            if left_corners is None or right_corners is None:
                raise CalibrationError("{}重新检测角点失败，请重新采集".format(label))
            left_views.append(left_corners)
            right_views.append(right_corners)
    object_points = board_object_points(board_size, square_size)
    result = dict(
        calibrator(
            object_points,
            left_views,
            right_views,
            image_size,
            cv2_module,
        )
    )
    passed = calibration_quality_passed(result)
    created = now_fn()
    payload = {
        "version": 1,
        "status": "pass" if passed else "fail",
        "created_at": created.isoformat(),
        "dataset_dir": str(dataset_roots[0]),
        "dataset_dirs": [str(path) for path in dataset_roots],
        "dataset_count": len(dataset_roots),
        "image_width": image_size[0],
        "image_height": image_size[1],
        "board_inner_corners": list(board_size),
        "square_size_m": square_size,
        "head_j11_deg": recorded_j11,
        "head_j12_deg": recorded_j12,
    }
    payload.update(result)
    payload["status"] = "pass" if passed else "fail"
    output_root = Path(record_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / "calibration_{}.yaml".format(_timestamp(created))
    save_yaml(output, payload)
    return output, payload


def find_latest_calibration(record_dir: Path = DEFAULT_RECORD_DIR) -> Path:
    """返回时间戳最新的合格标定文件。"""

    root = Path(record_dir)
    for path in sorted(root.glob("calibration_*.yaml"), reverse=True):
        try:
            load_calibration(path)
            return path
        except CalibrationError:
            continue
    raise CalibrationError("没有找到合格双目标定文件：{}".format(root))


def run_verify(
    record_dir: Path = DEFAULT_RECORD_DIR,
    calibration: Path = None,
    capture_pair_fn: Any = None,
    cv2_module: Any = None,
    show_window: Any = None,
    now_fn: Any = datetime.now,
    print_fn: Any = print,
) -> Path:
    """采集新图、应用最新合格标定，并保存带水平参考线的拼接图。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise CalibrationError("缺少OpenCV，无法验证双目标定") from exc
    calibration_path = (
        Path(calibration) if calibration is not None else find_latest_calibration(record_dir)
    )
    parameters = load_calibration(calibration_path)
    if capture_pair_fn is None:
        identify = load_identify()

        def capture_pair_fn():
            return capture_oriented_pair(
                identify.capture_argus_frames,
                identify.correct_frame_orientation,
            )

    try:
        left, right = capture_pair_fn()
    except Exception as exc:
        if isinstance(exc, CalibrationError):
            raise
        raise CalibrationError("验证图取帧失败：{}".format(exc)) from exc
    left_rectified, right_rectified = rectify_pair(
        left, right, parameters, cv2_module=cv2_module
    )
    preview = np.hstack((left_rectified, right_rectified))
    height, width = preview.shape[:2]
    for y in range(40, height, 40):
        cv2_module.line(preview, (0, y), (width - 1, y), (0, 255, 0), 1)
    cv2_module.line(
        preview,
        (left_rectified.shape[1], 0),
        (left_rectified.shape[1], height - 1),
        (0, 255, 255),
        1,
    )
    cv2_module.putText(
        preview,
        "screen_left sensor0",
        (12, 28),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2_module.LINE_AA,
    )
    cv2_module.putText(
        preview,
        "screen_right sensor1",
        (left_rectified.shape[1] + 12, 28),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2_module.LINE_AA,
    )
    root = Path(record_dir)
    root.mkdir(parents=True, exist_ok=True)
    output = root / "verify_{}.jpg".format(_timestamp(now_fn()))
    if not cv2_module.imwrite(str(output), preview):
        raise CalibrationError("无法保存校正验证图：{}".format(output))
    print_fn("校正验证图：{}".format(output))
    show = bool(os.environ.get("DISPLAY")) if show_window is None else bool(show_window)
    if show:
        try:
            cv2_module.imshow("ROBOTAC stereo rectification - press any key", preview)
            cv2_module.waitKey(0)
            cv2_module.destroyAllWindows()
        except Exception as exc:
            print_fn("[WARN] 无法显示窗口，已保留验证图：{}".format(exc))
    else:
        print_fn("[WARN] 未显示窗口，请把验证图复制到电脑查看")
    print_fn("[PASS] 已生成双目校正验证图；请核对同一特征是否位于相近水平线")
    return output


def run_measure(
    record_dir: Path = DEFAULT_RECORD_DIR,
    calibration: Path = None,
    sample_count: int = DEFAULT_MEASURE_SAMPLES,
    dataset_capturer: Any = None,
    image_reader: Any = None,
    detector: Any = detect_corners,
    cv2_module: Any = None,
    now_fn: Any = datetime.now,
    print_fn: Any = print,
) -> Path:
    """采集五组棋盘图，验证双目深度、15毫米尺度和极线误差。"""

    try:
        target = int(sample_count)
    except (TypeError, ValueError) as exc:
        raise CalibrationError("三维测量组数必须为正整数") from exc
    if target != DEFAULT_MEASURE_SAMPLES:
        raise CalibrationError("三维尺度检查固定采集5组，不能修改组数")
    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise CalibrationError("缺少OpenCV，无法进行双目三维测量") from exc
    if image_reader is None:
        image_reader = lambda path: cv2_module.imread(str(path), cv2_module.IMREAD_COLOR)
    if dataset_capturer is None:
        dataset_capturer = capture_dataset

    root = Path(record_dir)
    calibration_path = (
        Path(calibration) if calibration is not None else find_latest_calibration(root)
    )
    parameters = load_calibration(calibration_path)
    depth_root = root / "depth_checks"
    depth_root.mkdir(parents=True, exist_ok=True)
    print_fn("===== ROBOTAC屏幕双目三维尺度检查 =====")
    print_fn("标定文件：{}".format(calibration_path))
    print_fn("请采集{}组不同位置和距离的棋盘图；左右均显示OK时按s保存。".format(target))
    try:
        dataset_dir = Path(
            dataset_capturer(
                record_dir=depth_root,
                target_pairs=target,
                print_fn=print_fn,
                cv2_module=cv2_module,
            )
        )
    except Exception as exc:
        if isinstance(exc, CalibrationError):
            raise
        raise CalibrationError("三维尺度检查采集失败：{}".format(exc)) from exc
    metadata = load_dataset(dataset_dir)
    pairs = list(metadata["pairs"])
    if len(pairs) < target:
        raise CalibrationError("三维尺度检查需要{}组完整图像，当前只有{}组".format(target, len(pairs)))
    if (
        int(metadata["image_width"]) != int(parameters["image_width"])
        or int(metadata["image_height"]) != int(parameters["image_height"])
    ):
        raise CalibrationError("测量图像分辨率与标定文件不一致")

    board_size = tuple(metadata["board_inner_corners"])
    square_size = float(metadata["square_size_m"])
    samples = []
    dataset_root = Path(metadata["dataset_dir"])
    for index, pair in enumerate(pairs[:target], start=1):
        if not isinstance(pair, Mapping):
            raise CalibrationError("第{}组图像记录格式无效".format(index))
        try:
            left_path = resolve_dataset_image_path(dataset_root, pair["left"], "左图")
            right_path = resolve_dataset_image_path(dataset_root, pair["right"], "右图")
        except KeyError as exc:
            raise CalibrationError("第{}组图像记录不完整".format(index)) from exc
        sample_paths = {
            "index": index,
            "left": str(left_path),
            "right": str(right_path),
        }
        try:
            left_frame = image_reader(left_path)
            right_frame = image_reader(right_path)
            if left_frame is None or right_frame is None:
                raise CalibrationError("左右图像读取失败")
            left_values = np.asarray(left_frame)
            right_values = np.asarray(right_frame)
            expected_shape = (
                int(parameters["image_height"]),
                int(parameters["image_width"]),
                3,
            )
            if left_values.shape != expected_shape or right_values.shape != expected_shape:
                raise CalibrationError(
                    "左右图像必须为{}x{}的BGR三通道画面".format(
                        expected_shape[1], expected_shape[0]
                    )
                )
            left_corners = detector(left_frame, board_size, cv2_module)
            right_corners = detector(right_frame, board_size, cv2_module)
            if left_corners is None or right_corners is None:
                raise CalibrationError("左右画面未同时检测到完整棋盘角点")
            result = measure_checkerboard_3d(
                left_corners,
                right_corners,
                parameters,
                board_size=board_size,
                square_size_m=square_size,
                cv2_module=cv2_module,
            )
        except (CalibrationError, OSError, RuntimeError) as exc:
            reason = str(exc)
            failure = dict(sample_paths)
            failure.update(
                {
                    "status": "fail",
                    "status_zh": "未通过",
                    "failure_reason_zh": reason,
                    "result_zh": "第{}组未通过：{}".format(index, reason),
                }
            )
            samples.append(failure)
            print_fn("[WARN] {}".format(failure["result_zh"]))
            continue
        result["index"] = index
        result["left"] = sample_paths["left"]
        result["right"] = sample_paths["right"]
        result["status_zh"] = "通过" if result["status"] == "pass" else "未通过"
        result["result_zh"] = (
            "第{}组{}：中心X={:.3f}米，Y={:.3f}米，Z={:.3f}米；"
            "方格={:.2f}毫米；尺度误差={:.2f}%；极线P95={:.3f}像素"
        ).format(
            index,
            result["status_zh"],
            result["center_x_m"],
            result["center_y_m"],
            result["center_z_m"],
            result["median_square_m"] * 1000.0,
            result["scale_error_pct"],
            result["epipolar_p95_px"],
        )
        samples.append(result)
        print_fn(
            "第{}组：中心X={:.3f} m，Y={:.3f} m，Z={:.3f} m；方格={:.2f} mm；"
            "尺度误差={:.2f}%；极线P95={:.3f} px；{}".format(
                index,
                result["center_x_m"],
                result["center_y_m"],
                result["center_z_m"],
                result["median_square_m"] * 1000.0,
                result["scale_error_pct"],
                result["epipolar_p95_px"],
                "通过" if result["status"] == "pass" else "未通过",
            )
        )

    passed_count = sum(sample["status"] == "pass" for sample in samples)
    required_passes = 4
    successful_samples = [sample for sample in samples if sample["status"] == "pass"]
    if successful_samples:
        median_center = np.median(
            np.asarray(
                [
                    [sample["center_x_m"], sample["center_y_m"], sample["center_z_m"]]
                    for sample in successful_samples
                ],
                dtype=np.float64,
            ),
            axis=0,
        )
        median_square = float(
            np.median([sample["median_square_m"] for sample in successful_samples])
        )
        median_scale_error = float(
            np.median([sample["scale_error_pct"] for sample in successful_samples])
        )
        median_epipolar_p95 = float(
            np.median([sample["epipolar_p95_px"] for sample in successful_samples])
        )
    else:
        median_center = None
        median_square = None
        median_scale_error = None
        median_epipolar_p95 = None
    passed = (
        bool(successful_samples)
        and passed_count >= required_passes
        and median_scale_error <= MAX_DEPTH_SCALE_ERROR_PCT
        and median_epipolar_p95 <= MAX_DEPTH_EPIPOLAR_P95_PX
    )
    created = now_fn()
    payload = {
        "version": 1,
        "status": "pass" if passed else "fail",
        "status_zh": "通过" if passed else "未通过",
        "created_at": created.isoformat(),
        "coordinate_frame_zh": "棋盘中心XYZ使用左校正相机坐标系；X向右、Y向下、Z向前",
        "calibration_file": str(calibration_path),
        "dataset_dir": str(dataset_root),
        "sample_count": len(samples),
        "passed_sample_count": passed_count,
        "required_passed_sample_count": required_passes,
        "known_square_m": square_size,
        "max_scale_error_pct": MAX_DEPTH_SCALE_ERROR_PCT,
        "max_epipolar_p95_px": MAX_DEPTH_EPIPOLAR_P95_PX,
        "median_center_x_m": None if median_center is None else float(median_center[0]),
        "median_center_y_m": None if median_center is None else float(median_center[1]),
        "median_center_z_m": None if median_center is None else float(median_center[2]),
        "median_square_m": median_square,
        "median_scale_error_pct": median_scale_error,
        "median_epipolar_p95_px": median_epipolar_p95,
        "samples": samples,
    }
    if successful_samples:
        payload["summary_zh"] = (
            "双目三维尺度检查{}：通过{}/5组；方格边长中位数={:.2f}毫米；"
            "尺度误差中位数={:.2f}%；极线P95中位数={:.3f}像素"
        ).format(
            payload["status_zh"],
            passed_count,
            median_square * 1000.0,
            median_scale_error,
            median_epipolar_p95,
        )
    else:
        payload["summary_zh"] = "双目三维尺度检查未通过：5组均无有效测量数据"
    output = depth_root / "depth_check_{}.yaml".format(_timestamp(created))
    save_yaml(output, payload)
    print_fn("===== ROBOTAC屏幕双目三维尺度结果 =====")
    print_fn("通过组数：{}/{}（至少需要{}组）".format(passed_count, len(samples), required_passes))
    if successful_samples:
        print_fn("中心深度中位数：{:.3f} m".format(payload["median_center_z_m"]))
        print_fn(
            "方格边长中位数：{:.2f} mm；尺度误差中位数：{:.2f}%".format(
                median_square * 1000.0, median_scale_error
            )
        )
        print_fn("极线P95中位数：{:.3f} px".format(median_epipolar_p95))
    else:
        print_fn("三维测量汇总：无有效数据")
    print_fn("测量记录：{}".format(output))
    if not passed:
        raise CalibrationError("双目三维尺度检查未通过，请检查标定板、左右同步和标定文件")
    print_fn("[PASS] 双目三维尺度检查通过")
    return output


def run_calibrate(
    record_dir: Path = DEFAULT_RECORD_DIR,
    dataset: Any = None,
    print_fn: Any = print,
) -> Path:
    if dataset is None:
        sources = [find_latest_dataset(record_dir)]
    elif isinstance(dataset, (str, os.PathLike)):
        sources = [Path(dataset)]
    else:
        sources = [Path(path) for path in dataset]
    output, payload = calibrate_dataset(sources, record_dir=record_dir)
    print_fn("===== ROBOTAC屏幕双目标定结果 =====")
    print_fn("数据集数量：{}".format(len(sources)))
    for index, source in enumerate(sources, start=1):
        print_fn("  第{}批：{}".format(index, source))
    print_fn("有效图像对：{}".format(payload["pair_count"]))
    print_fn("左相机RMS：{:.4f} px".format(payload["left_rms_px"]))
    print_fn("右相机RMS：{:.4f} px".format(payload["right_rms_px"]))
    print_fn("双目RMS：{:.4f} px".format(payload["stereo_rms_px"]))
    print_fn("极线垂直误差：中位数={:.4f} px，P95={:.4f} px".format(
        payload["epipolar_median_px"], payload["epipolar_p95_px"]
    ))
    print_fn("标定文件：{}".format(output))
    if payload["status"] != "pass":
        raise CalibrationError("标定质量未通过，请重新采集更多不同姿态的图像")
    print_fn("[PASS] 双目标定质量通过")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ROBOTAC屏幕双目相机标定")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="交互采集左右棋盘图像")
    capture.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    capture.add_argument("--target-pairs", type=int, default=DEFAULT_TARGET_PAIRS)
    calibrate = commands.add_parser("calibrate", help="标定最新或指定数据集")
    calibrate.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    calibrate.add_argument(
        "--dataset",
        type=Path,
        action="append",
        help="采集数据集路径；可重复输入以合并多批数据",
    )
    verify = commands.add_parser("verify", help="采集新图并验证极线校正")
    verify.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    verify.add_argument("--calibration", type=Path)
    measure = commands.add_parser("measure", help="用15毫米棋盘格检查双目三维尺度")
    measure.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    measure.add_argument("--calibration", type=Path)
    measure.set_defaults(samples=DEFAULT_MEASURE_SAMPLES)
    return parser


def main(
    argv: Sequence[str] = None,
    capture_runner: Any = None,
    calibrate_runner: Any = None,
    verify_runner: Any = None,
    measure_runner: Any = None,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "capture":
            (capture_runner or capture_dataset)(
                record_dir=args.record_dir,
                target_pairs=args.target_pairs,
            )
        elif args.command == "calibrate":
            (calibrate_runner or run_calibrate)(
                record_dir=args.record_dir,
                dataset=args.dataset,
            )
        elif args.command == "verify":
            (verify_runner or run_verify)(
                record_dir=args.record_dir,
                calibration=args.calibration,
            )
        else:
            (measure_runner or run_measure)(
                record_dir=args.record_dir,
                calibration=args.calibration,
                sample_count=args.samples,
            )
        return 0
    except (CalibrationError, OSError, RuntimeError, EOFError, KeyboardInterrupt) as exc:
        print("[FAIL] {}".format(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
