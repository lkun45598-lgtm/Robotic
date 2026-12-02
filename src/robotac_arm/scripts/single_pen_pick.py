#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROBOTAC左臂单支笔分阶段夹取；默认只生成离线计划。"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "single_pen_pick.yaml"
DEFAULT_RECORD_DIR = Path("/home/elephant/robotac_records/task16/single_pen_pick")


class SinglePenPickError(RuntimeError):
    """感知、变换或安全门控不允许继续时抛出。"""


def _yaml():
    try:
        import yaml
        return yaml
    except ImportError as exc:
        raise SinglePenPickError("缺少PyYAML，无法读取单笔夹取配置") from exc


def _read_json(path):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SinglePenPickError("无法读取JSON：{}".format(path)) from exc
    if not isinstance(payload, dict):
        raise SinglePenPickError("JSON顶层必须为字典")
    return payload


def _read_yaml(path):
    try:
        payload = _yaml().safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SinglePenPickError("无法读取YAML：{}".format(path)) from exc
    if not isinstance(payload, dict):
        raise SinglePenPickError("YAML顶层必须为字典")
    return payload


def load_config(path):
    return _read_yaml(path)


def _finite(value, label):
    if isinstance(value, bool) or value is None:
        raise SinglePenPickError("{}必须是有限数值".format(label))
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SinglePenPickError("{}必须是有限数值".format(label)) from exc
    if not math.isfinite(number):
        raise SinglePenPickError("{}必须是有限数值".format(label))
    return number


def _vector(value, size, label):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise SinglePenPickError("{}必须是{}维数组".format(label, size))
    return [_finite(item, label) for item in value]


def _parse_utc(value):
    if not isinstance(value, str) or not value:
        raise SinglePenPickError("快照缺少captured_utc")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise SinglePenPickError("快照captured_utc格式无效") from exc
    if parsed.tzinfo is None:
        raise SinglePenPickError("快照captured_utc必须包含时区")
    return parsed.astimezone(timezone.utc)


def _validate_config(config):
    if not isinstance(config, dict) or config.get("schema_version") != 2:
        raise SinglePenPickError("单笔夹取配置必须是schema_version=2")
    if config.get("arm") != "left" or config.get("device") != "/dev/left_arm":
        raise SinglePenPickError("首版只允许左臂/dev/left_arm")
    rpy = _vector(config.get("reference_rpy_deg"), 3, "reference_rpy_deg")
    hover = _finite(config.get("hover_height_m"), "hover_height_m")
    lift = _finite(config.get("lift_height_m"), "lift_height_m")
    max_age = _finite(config.get("snapshot_max_age_s"), "snapshot_max_age_s")
    if hover <= 0 or lift <= 0 or max_age <= 0:
        raise SinglePenPickError("高度和快照时效必须为正数")
    tcp = config.get("tcp_correction")
    if not isinstance(tcp, dict) or tcp.get("status") not in (
        "pending_hover_measurement", "verified"
    ):
        raise SinglePenPickError("tcp_correction.status无效")
    tcp_mm = _vector(tcp.get("offset_mm"), 3, "tcp_correction.offset_mm")
    bounds = config.get("workspace_bounds_m")
    if not isinstance(bounds, dict):
        raise SinglePenPickError("缺少保守工作空间")
    normalized_bounds = {}
    for axis in ("x", "y", "z"):
        pair = _vector(bounds.get(axis), 2, "workspace_bounds_m.{}".format(axis))
        if pair[0] >= pair[1]:
            raise SinglePenPickError("工作空间{}上下界无效".format(axis))
        normalized_bounds[axis] = pair
    _joint_solver_config(config)
    _motion_config(config)
    _vertical_taught_config(config)
    return rpy, hover, lift, max_age, tcp, tcp_mm, normalized_bounds


def _validate_handeye(handeye):
    if not isinstance(handeye, dict) or handeye.get("arm") != "left":
        raise SinglePenPickError("手眼YAML必须属于左臂")
    matrix = handeye.get("camera_to_arm_target")
    if not isinstance(matrix, list) or len(matrix) != 4:
        raise SinglePenPickError("手眼变换必须是4x4矩阵")
    converted = [_vector(row, 4, "camera_to_arm_target") for row in matrix]
    if any(abs(converted[3][i] - expected) > 1e-9 for i, expected in enumerate((0, 0, 0, 1))):
        raise SinglePenPickError("手眼变换最后一行不是有效齐次坐标")
    statistics = handeye.get("statistics")
    if not isinstance(statistics, dict):
        raise SinglePenPickError("手眼YAML缺少训练统计")
    train_count = int(_finite(statistics.get("train_count"), "train_count"))
    ratio = _finite(statistics.get("inlier_ratio"), "inlier_ratio")
    maximum = _finite(statistics.get("euclidean_max_m"), "euclidean_max_m")
    if train_count < 16 or ratio < 0.95 or maximum > 0.01:
        raise SinglePenPickError("手眼训练质量未达到首次悬停门限")
    return converted


def _validate_snapshot(snapshot, max_age_s, now):
    if not isinstance(snapshot, dict) or snapshot.get("version") != 1:
        raise SinglePenPickError("单笔快照版本无效")
    if snapshot.get("view") != "center":
        raise SinglePenPickError("首次夹取只允许J12=0中心视角快照")
    pens = snapshot.get("pens")
    if snapshot.get("pen_count") != 1 or not isinstance(pens, list) or len(pens) != 1:
        raise SinglePenPickError("单笔夹取必须恰好识别到一支笔")
    captured = _parse_utc(snapshot.get("captured_utc"))
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise SinglePenPickError("当前时间必须包含时区")
    age = (current.astimezone(timezone.utc) - captured).total_seconds()
    if age < -5.0 or age > max_age_s:
        raise SinglePenPickError("单笔快照已过期或时间无效")
    point = _vector(pens[0].get("grasp_center_common_m"), 3, "grasp_center_common_m")
    return point, age


def _transform_point(matrix, point):
    homogeneous = point + [1.0]
    result = [
        sum(matrix[row][column] * homogeneous[column] for column in range(4))
        for row in range(4)
    ]
    if abs(result[3]) < 1e-9:
        raise SinglePenPickError("手眼变换得到无效齐次坐标")
    return [result[index] / result[3] for index in range(3)]


def _rounded_point(values):
    return [round(float(value), 12) for value in values]


def _angle_distance_deg(left, right):
    return abs((float(left) - float(right) + 180.0) % 360.0 - 180.0)


def load_joint_samples(root, reference_rpy_deg, orientation_tolerance_deg):
    """Load fixed-RPY joint targets that were actually recorded on the arm."""

    directory = Path(root)
    reference = _vector(reference_rpy_deg, 3, "reference_rpy_deg")
    tolerance = _finite(
        orientation_tolerance_deg, "orientation_tolerance_deg"
    )
    if not directory.is_dir():
        raise SinglePenPickError("关节样本目录不存在：{}".format(directory))
    if tolerance <= 0:
        raise SinglePenPickError("关节样本姿态门限必须为正数")

    samples = []
    for path in sorted(directory.rglob("sample.json")):
        try:
            payload = _read_json(path)
            if payload.get("arm") != "left" or payload.get("split") != "train":
                continue
            angles = _vector(payload.get("angles_deg"), 6, "angles_deg")
            coords = _vector(payload.get("coords_mm_deg"), 6, "coords_mm_deg")
        except SinglePenPickError:
            continue
        rpy_error = max(
            _angle_distance_deg(actual, expected)
            for actual, expected in zip(coords[3:], reference)
        )
        if rpy_error > tolerance:
            continue
        samples.append(
            {
                "sample_id": str(payload.get("sample_id") or path.parent.name),
                "source_file": str(path),
                "board_session_id": payload.get("board_session_id"),
                "angles_deg": _rounded_point(angles),
                "coords_mm_deg": _rounded_point(coords),
            }
        )
    if not samples:
        raise SinglePenPickError("关节样本目录中没有合格的六关节真机样本")
    return samples


def resolve_joint_waypoint(stage, target_coords_mm_deg, samples):
    """Resolve a Cartesian target to the nearest recorded joint sample."""

    target = _vector(target_coords_mm_deg, 6, "阶段目标")
    if not samples:
        raise SinglePenPickError("没有可用于关节解的真机样本")

    def distance(sample):
        sample_coords = _vector(
            sample.get("coords_mm_deg"), 6, "样本coords_mm_deg"
        )
        return math.sqrt(
            sum(
                (target[index] - sample_coords[index]) ** 2
                for index in range(3)
            )
        )

    nearest = min(samples, key=distance)
    nearest_distance = distance(nearest)
    return {
        "stage": str(stage),
        "resolved": True,
        "target_coords_mm_deg": _rounded_point(target),
        "sample_id": str(nearest.get("sample_id")),
        "sample_file": str(nearest.get("source_file")),
        "board_session_id": nearest.get("board_session_id"),
        "sample_coords_mm_deg": _rounded_point(nearest["coords_mm_deg"]),
        "angles_deg": _rounded_point(
            _vector(nearest.get("angles_deg"), 6, "样本angles_deg")
        ),
        "distance_mm": round(nearest_distance, 6),
        "reason": None,
    }


def _joint_solver_config(config):
    policy = config.get("joint_solver") if isinstance(config, dict) else None
    if not isinstance(policy, dict):
        raise SinglePenPickError("配置缺少joint_solver")
    if policy.get("method") != "verified_nearest_sample":
        raise SinglePenPickError("joint_solver.method只允许verified_nearest_sample")
    orientation = _finite(
        policy.get("orientation_tolerance_deg"),
        "joint_solver.orientation_tolerance_deg",
    )
    if orientation <= 0:
        raise SinglePenPickError("关节样本姿态门限必须为正数")
    return orientation


def _vertical_taught_config(config):
    policy = config.get("vertical_taught_waypoints") if isinstance(config, dict) else None
    if policy is None:
        return None
    if not isinstance(policy, dict) or policy.get("status") != "verified":
        raise SinglePenPickError("vertical_taught_waypoints必须是verified")
    if policy.get("table_normal_axis") != "y" or policy.get("lift_direction") != "negative":
        raise SinglePenPickError("左臂垂直示教只允许沿Y负方向抬升")

    normalized = {
        "status": "verified",
        "table_normal_axis": "y",
        "lift_direction": "negative",
    }
    for stage in ("grasp", "lift"):
        waypoint = policy.get(stage)
        if not isinstance(waypoint, dict):
            raise SinglePenPickError("垂直示教缺少{}路点".format(stage))
        normalized[stage] = {
            "angles_deg": _vector(
                waypoint.get("angles_deg"), 6, "垂直示教{}关节角".format(stage)
            ),
            "coords_mm_deg": _vector(
                waypoint.get("coords_mm_deg"), 6, "垂直示教{}末端坐标".format(stage)
            ),
        }

    grasp_xyz = normalized["grasp"]["coords_mm_deg"][:3]
    lift_xyz = normalized["lift"]["coords_mm_deg"][:3]
    if lift_xyz[1] >= grasp_xyz[1]:
        raise SinglePenPickError("垂直抬升点必须位于抓取点Y负方向")
    if max(abs(lift_xyz[index] - grasp_xyz[index]) for index in (0, 2)) > 5.0:
        raise SinglePenPickError("垂直抬升点在桌面平面内偏移超过5毫米")
    return normalized


def attach_joint_waypoints(plan, samples, config):
    """Attach independently resolved real-arm joint targets to a pick plan."""

    _orientation = _joint_solver_config(config)
    enriched = dict(plan)
    vertical = _vertical_taught_config(config)
    if vertical is not None:
        def taught_waypoint(stage, source_stage):
            source = vertical[source_stage]
            return {
                "stage": stage,
                "resolved": True,
                "target_coords_mm_deg": _rounded_point(
                    plan["{}_coords_mm_deg".format(stage)]
                ),
                "sample_id": "verified_vertical_taught_{}".format(source_stage),
                "sample_file": "vertical_taught_waypoints",
                "board_session_id": None,
                "sample_coords_mm_deg": _rounded_point(source["coords_mm_deg"]),
                "angles_deg": _rounded_point(source["angles_deg"]),
                "distance_mm": 0.0,
                "reason": None,
                "source": "verified_vertical_taught",
            }

        waypoints = {
            "hover": taught_waypoint("hover", "lift"),
            "grasp": taught_waypoint("grasp", "grasp"),
            "lift": taught_waypoint("lift", "lift"),
        }
    else:
        waypoints = {
            stage: resolve_joint_waypoint(
                stage,
                plan["{}_coords_mm_deg".format(stage)],
                samples,
            )
            for stage in ("hover", "grasp", "lift")
        }
    enriched["joint_waypoints"] = waypoints
    enriched["hover_ready"] = bool(waypoints["hover"]["resolved"])
    enriched["grasp_ready"] = bool(
        plan.get("grasp_authorized_by_config")
        and all(waypoints[stage]["resolved"] for stage in ("hover", "grasp", "lift"))
    )
    return enriched


def _in_workspace(point, bounds):
    return all(
        bounds[axis][0] <= point[index] <= bounds[axis][1]
        for index, axis in enumerate(("x", "y", "z"))
    )


def coords_mm_deg(point_m, rpy_deg):
    point = _vector(point_m, 3, "米制目标")
    rpy = _vector(rpy_deg, 3, "末端RPY")
    return _rounded_point([value * 1000.0 for value in point] + rpy)


def build_pick_plan(snapshot, handeye, config, now=None):
    rpy, hover_height, lift_height, max_age, tcp, tcp_mm, bounds = _validate_config(config)
    matrix = _validate_handeye(handeye)
    camera_point, age = _validate_snapshot(snapshot, max_age, now)
    raw = _rounded_point(_transform_point(matrix, camera_point))
    vertical = _vertical_taught_config(config)
    if vertical is not None:
        grasp_coords = _rounded_point(vertical["grasp"]["coords_mm_deg"])
        lift_coords = _rounded_point(vertical["lift"]["coords_mm_deg"])
        grasp = _rounded_point([value / 1000.0 for value in grasp_coords[:3]])
        lift = _rounded_point([value / 1000.0 for value in lift_coords[:3]])
        hover = list(lift)
        hover_coords = list(lift_coords)
        rpy = list(grasp_coords[3:])
        positioning_mode = "verified_vertical_taught"
        tcp_status = "verified_vertical_taught"
        grasp_authorized = True
    else:
        grasp = _rounded_point([raw[i] + tcp_mm[i] / 1000.0 for i in range(3)])
        hover = _rounded_point([grasp[0], grasp[1], grasp[2] + hover_height])
        lift = _rounded_point([grasp[0], grasp[1], grasp[2] + lift_height])
        grasp_coords = coords_mm_deg(grasp, rpy)
        hover_coords = coords_mm_deg(hover, rpy)
        lift_coords = coords_mm_deg(lift, rpy)
        positioning_mode = "handeye_nearest_sample"
        tcp_status = tcp["status"]
        grasp_authorized = tcp["status"] == "verified"
    for label, point in (("raw", raw), ("grasp", grasp), ("hover", hover), ("lift", lift)):
        if not _in_workspace(point, bounds):
            raise SinglePenPickError("{}目标超出保守工作空间：{}".format(label, point))
    return {
        "version": 1,
        "arm": "left",
        "snapshot_age_s": round(age, 6),
        "camera_point_common_m": _rounded_point(camera_point),
        "raw_target_m": raw,
        "tcp_offset_mm": _rounded_point(tcp_mm),
        "tcp_status": tcp_status,
        "positioning_mode": positioning_mode,
        "grasp_authorized_by_config": grasp_authorized,
        "grasp_target_m": grasp,
        "hover_target_m": hover,
        "lift_target_m": lift,
        "reference_rpy_deg": _rounded_point(rpy),
        "hover_coords_mm_deg": _rounded_point(hover_coords),
        "grasp_coords_mm_deg": _rounded_point(grasp_coords),
        "lift_coords_mm_deg": _rounded_point(lift_coords),
    }


def _no_error(value):
    return value in (None, 0, False, [], [0], (0,)) or (
        isinstance(value, (list, tuple))
        and all(item in (None, 0, False) for item in value)
    )


def _safe_feedback(arm):
    power = arm.is_power_on()
    moving = arm.is_moving()
    error = arm.get_error_information()
    angles = arm.get_angles()
    coords = arm.get_coords()
    if power not in (1, True) or moving not in (0, False) or not _no_error(error):
        raise SinglePenPickError(
            "机械臂非安全静止状态：power={!r}, moving={!r}, error={!r}".format(
                power, moving, error
            )
        )
    return {
        "power_on": True,
        "is_moving": False,
        "error_information": error,
        "angles_deg": _vector(angles, 6, "机械臂关节反馈"),
        "coords_mm_deg": _vector(coords, 6, "机械臂坐标反馈"),
    }


def _motion_config(config):
    motion = config.get("motion")
    if not isinstance(motion, dict):
        raise SinglePenPickError("配置缺少motion")
    speed = int(_finite(motion.get("speed"), "motion.speed"))
    timeout = _finite(motion.get("timeout_s"), "motion.timeout_s")
    joint_tolerance = _finite(
        motion.get("joint_arrival_tolerance_deg"),
        "motion.joint_arrival_tolerance_deg",
    )
    cartesian_tolerance = _finite(
        motion.get("sample_cartesian_tolerance_mm"),
        "motion.sample_cartesian_tolerance_mm",
    )
    if (
        not 1 <= speed <= 100
        or timeout <= 0
        or joint_tolerance <= 0
        or cartesian_tolerance <= 0
    ):
        raise SinglePenPickError("motion速度、超时或关节执行门限无效")
    return speed, timeout, joint_tolerance, cartesian_tolerance


def _confirm(input_fn, prompt):
    if input_fn is input and not sys.stdin.isatty():
        raise SinglePenPickError("真机运动需要交互式终端确认")
    if str(input_fn(prompt)).strip().lower() != "y":
        raise SinglePenPickError("操作员未确认，未发送或继续运动")


def _stop_best_effort(arm):
    if arm is None:
        return
    stop = getattr(arm, "stop", None)
    if callable(stop):
        try:
            stop()
        except Exception:
            pass


def _require_joint_waypoint(plan, stage):
    waypoints = plan.get("joint_waypoints") if isinstance(plan, dict) else None
    waypoint = waypoints.get(stage) if isinstance(waypoints, dict) else None
    if not isinstance(waypoint, dict) or not waypoint.get("resolved"):
        raise SinglePenPickError("{}阶段缺少真机关节解".format(stage))
    _vector(waypoint.get("angles_deg"), 6, "{}关节解".format(stage))
    _vector(
        waypoint.get("sample_coords_mm_deg"),
        6,
        "{}样本末端坐标".format(stage),
    )
    return waypoint


def _feedback_errors(feedback, waypoint):
    actual_angles = _vector(feedback.get("angles_deg"), 6, "机械臂关节反馈")
    target_angles = _vector(waypoint.get("angles_deg"), 6, "样本关节目标")
    actual_coords = _vector(feedback.get("coords_mm_deg"), 6, "机械臂坐标反馈")
    sample_coords = _vector(
        waypoint.get("sample_coords_mm_deg"), 6, "样本末端坐标"
    )
    return {
        "joint_max_error_deg": max(
            abs(actual - target)
            for actual, target in zip(actual_angles, target_angles)
        ),
        "xyz_max_error_mm": max(
            abs(actual_coords[index] - sample_coords[index])
            for index in range(3)
        ),
        "rpy_max_error_deg": max(
            _angle_distance_deg(actual_coords[index], sample_coords[index])
            for index in range(3, 6)
        ),
    }


def _verify_waypoint_feedback(feedback, waypoint, config, label):
    _speed, _timeout, joint_tolerance, cartesian_tolerance = _motion_config(config)
    orientation_tolerance = _joint_solver_config(config)
    errors = _feedback_errors(feedback, waypoint)
    if errors["joint_max_error_deg"] > joint_tolerance:
        raise SinglePenPickError(
            "{}关节反馈误差超过{:.1f}度".format(label, joint_tolerance)
        )
    if errors["xyz_max_error_mm"] > cartesian_tolerance:
        raise SinglePenPickError(
            "{}末端XYZ反馈误差超过{:.1f}毫米".format(
                label, cartesian_tolerance
            )
        )
    if errors["rpy_max_error_deg"] > orientation_tolerance:
        raise SinglePenPickError(
            "{}末端RPY反馈误差超过{:.1f}度".format(
                label, orientation_tolerance
            )
        )
    result = dict(feedback)
    result.update(errors)
    result["sample_id"] = waypoint.get("sample_id")
    return result


def _require_target_within_joint_limits(arm, target, label):
    minimum_getter = getattr(arm, "get_joint_min_angle", None)
    maximum_getter = getattr(arm, "get_joint_max_angle", None)
    if not callable(minimum_getter) or not callable(maximum_getter):
        raise SinglePenPickError("Mercury缺少关节限位读取接口")
    limits = []
    for joint_id, desired in enumerate(target, 1):
        lower = _finite(minimum_getter(joint_id), "J{}最小限位".format(joint_id))
        upper = _finite(maximum_getter(joint_id), "J{}最大限位".format(joint_id))
        if lower >= upper:
            raise SinglePenPickError("J{}硬件限位反馈无效".format(joint_id))
        if desired < lower or desired > upper:
            raise SinglePenPickError(
                "{}J{}目标{:.2f}度超出硬件限位[{:.2f}, {:.2f}]".format(
                    label, joint_id, desired, lower, upper
                )
            )
        limits.append([lower, upper])
    return limits


def _move_joints_and_verify(arm, waypoint, config, label):
    if not isinstance(waypoint, dict) or not waypoint.get("resolved"):
        raise SinglePenPickError("{}缺少可执行的真机关节解".format(label))
    target = _vector(waypoint.get("angles_deg"), 6, "{}关节解".format(label))
    _safe_feedback(arm)
    speed, timeout, _joint_tolerance, _cartesian_tolerance = _motion_config(config)
    _require_target_within_joint_limits(arm, target, label)
    sender = getattr(arm, "sync_send_angles", None)
    if not callable(sender):
        raise SinglePenPickError("Mercury缺少sync_send_angles")
    result = sender(list(target), speed, timeout)
    if result != 1:
        raise SinglePenPickError(
            "{}关节目标未在时限内到位，sync_send_angles={!r}".format(
                label, result
            )
        )
    _stop_best_effort(arm)
    feedback = _safe_feedback(arm)
    return _verify_waypoint_feedback(feedback, waypoint, config, label)


def _atomic_record(record_dir, command, payload):
    directory = Path(record_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = directory / "single_pen_{}_{}.json".format(command, stamp)
    temporary = destination.with_name(".{}.{}.tmp".format(destination.name, os.getpid()))
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return destination


def _record_failure(record_dir, command, plan, exc):
    try:
        _atomic_record(
            record_dir,
            command,
            {
                "result": "failed",
                "command": command,
                "reason": str(exc),
                "plan": plan,
                "at": datetime.now(timezone.utc).isoformat(),
            },
        )
    except Exception:
        pass


def execute_hover(plan, config, mercury_factory, input_fn=input, record_dir=DEFAULT_RECORD_DIR):
    """Move only to the pre-grasp hover target after an independent gate."""

    if not plan.get("hover_ready"):
        raise SinglePenPickError("悬停阶段缺少真机关节解")
    waypoint = _require_joint_waypoint(plan, "hover")
    _confirm(input_fn, "HOVER：已移开棋盘/标定笔并看守急停？输入 y：")
    arm = None
    try:
        arm = mercury_factory(config["device"])
        feedback = _move_joints_and_verify(arm, waypoint, config, "悬停点")
        result = {
            "result": "passed",
            "command": "hover",
            "plan": plan,
            "feedback": feedback,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        result["record_file"] = str(_atomic_record(record_dir, "hover", result))
        return result
    except Exception as exc:
        _record_failure(record_dir, "hover", plan, exc)
        if isinstance(exc, SinglePenPickError):
            raise
        raise SinglePenPickError("悬停执行失败：{}".format(exc)) from exc
    finally:
        _stop_best_effort(arm)


def _gripper_config(config):
    policy = config.get("gripper")
    if not isinstance(policy, dict):
        raise SinglePenPickError("配置缺少gripper")
    mode_value = _finite(policy.get("mode"), "gripper.mode")
    open_value_raw = _finite(policy.get("open_value"), "gripper.open_value")
    close_value_raw = _finite(policy.get("close_value"), "gripper.close_value")
    speed_value = _finite(policy.get("speed"), "gripper.speed")
    for label, value in (
        ("gripper.mode", mode_value),
        ("gripper.open_value", open_value_raw),
        ("gripper.close_value", close_value_raw),
        ("gripper.speed", speed_value),
    ):
        if value != int(value):
            raise SinglePenPickError("{}必须是整数".format(label))
    mode = int(mode_value)
    open_value = int(open_value_raw)
    close_value = int(close_value_raw)
    speed = int(speed_value)
    if mode < 0 or not 0 <= open_value <= 100 or not 0 <= close_value <= 100 or not 1 <= speed <= 100:
        raise SinglePenPickError("夹爪模式、开合值或速度无效")
    return mode, open_value, close_value, speed


def _set_gripper(arm, target, speed):
    setter = getattr(arm, "set_gripper_value", None)
    if not callable(setter):
        raise SinglePenPickError("Mercury缺少set_gripper_value")
    setter(target, speed)


def execute_grasp(plan, config, mercury_factory, input_fn=input, record_dir=DEFAULT_RECORD_DIR):
    """Open, descend, close, confirm contact, then lift in one separately gated run."""

    if not plan.get("grasp_authorized_by_config"):
        raise SinglePenPickError("TCP修正或垂直示教未经verified确认，拒绝grasp")
    if not plan.get("grasp_ready"):
        raise SinglePenPickError("抓取阶段关节解不完整，拒绝grasp")
    hover_waypoint = _require_joint_waypoint(plan, "hover")
    grasp_waypoint = _require_joint_waypoint(plan, "grasp")
    lift_waypoint = _require_joint_waypoint(plan, "lift")
    _confirm(input_fn, "GRASP：已确认悬停位置、单笔和急停安全？输入 y：")
    arm = None
    try:
        arm = mercury_factory(config["device"])
        start = _safe_feedback(arm)
        _verify_waypoint_feedback(
            start, hover_waypoint, config, "抓取开始悬停点"
        )
        mode, open_value, close_value, gripper_speed = _gripper_config(config)
        mode_setter = getattr(arm, "set_gripper_mode", None)
        if not callable(mode_setter):
            raise SinglePenPickError("Mercury缺少set_gripper_mode")
        mode_setter(mode)
        enabler = getattr(arm, "set_gripper_enabled", None)
        if callable(enabler):
            enabler(1)
        _set_gripper(arm, open_value, gripper_speed)
        descend_feedback = _move_joints_and_verify(
            arm, grasp_waypoint, config, "抓取下降点"
        )
        _set_gripper(arm, close_value, gripper_speed)
        getter = getattr(arm, "get_gripper_value", None)
        raw_gripper = getter() if callable(getter) else None
        # 未经独立标定的夹爪位置值只能作为记录，不能证明物体已被夹住。
        # 首版无论反馈是否为有限数值，都要求现场操作员目视确认后才抬升。
        automatic_feedback = False
        if str(input_fn("目视确认已经夹住单支笔？输入 y：")).strip().lower() != "y":
            raise SinglePenPickError("操作员未确认夹住，禁止抬升")
        operator_confirmed = True
        lift_feedback = _move_joints_and_verify(
            arm, lift_waypoint, config, "夹持抬升点"
        )
        result = {
            "result": "passed",
            "command": "grasp",
            "plan": plan,
            "descend_feedback": descend_feedback,
            "lift_feedback": lift_feedback,
            "gripper_feedback": raw_gripper,
            "automatic_gripper_feedback": automatic_feedback,
            "operator_confirmed_grasp": operator_confirmed,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        result["record_file"] = str(_atomic_record(record_dir, "grasp", result))
        return result
    except Exception as exc:
        _record_failure(record_dir, "grasp", plan, exc)
        if isinstance(exc, SinglePenPickError):
            raise
        raise SinglePenPickError("夹取执行失败：{}".format(exc)) from exc
    finally:
        _stop_best_effort(arm)


def build_parser():
    parser = argparse.ArgumentParser(description="ROBOTAC左臂单支笔分阶段夹取")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--handeye", type=Path, required=True)
    parser.add_argument("--joint-samples-dir", type=Path, required=True)
    parser.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="离线计算；不连接机械臂")
    hover = commands.add_parser("hover", help="只移动到悬停点")
    hover.add_argument("--execute", action="store_true")
    grasp = commands.add_parser("grasp", help="独立授权下降、合爪和抬升")
    grasp.add_argument("--execute", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        plan = build_pick_plan(
            _read_json(args.snapshot), _read_yaml(args.handeye), config
        )
        orientation = _joint_solver_config(config)
        if _vertical_taught_config(config) is not None:
            samples = []
        else:
            samples = load_joint_samples(
                args.joint_samples_dir,
                config["reference_rpy_deg"],
                orientation,
            )
        plan = attach_joint_waypoints(plan, samples, config)
        if args.command == "plan" or not getattr(args, "execute", False):
            print(json.dumps({"result": "planned", "command": args.command, "plan": plan}, ensure_ascii=False, indent=2))
            return 0
        try:
            from pymycobot import Mercury
        except ImportError as exc:
            raise SinglePenPickError("缺少pymycobot，无法执行真机动作") from exc
        if args.command == "hover":
            result = execute_hover(plan, config, Mercury, input, args.record_dir)
        elif args.command == "grasp":
            result = execute_grasp(plan, config, Mercury, input, args.record_dir)
        else:
            raise SinglePenPickError("未知真机命令")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except SinglePenPickError as exc:
        print("[FAIL] {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
