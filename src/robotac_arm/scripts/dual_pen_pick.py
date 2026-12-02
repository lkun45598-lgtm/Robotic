#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ROBOTAC 动态双笔规划与分阶段协调入口。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import numbers
import os
import queue
import stat
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional, Sequence, Tuple


_TOP_LEVEL_FIELDS = {
    "schema_version",
    "status",
    "common_frame",
    "table_plane_axes",
    "table_polygon_common_m",
    "overlap_polygon_common_m",
    "arms",
    "routing",
    "motion",
    "gripper",
    "records",
}
_ARM_FIELDS = {
    "device",
    "grid",
    "handeye",
    "target_offset_common_xz_m",
    "pen_axis_reference_deg",
    "release_depth_fraction",
}
_ROUTING_FIELDS = {
    "min_parallel_target_separation_m",
    "min_barycentric_margin",
    "tie_break_arm",
    "same_side_policy",
}
_MOTION_FIELDS = {
    "max_joint_step_deg",
    "joint_arrival_tolerance_deg",
    "stage_timeout_s",
    "speed",
    "max_abs_j6_correction_deg",
    "j6_limit_margin_deg",
    "start_tolerance_deg",
}
_MOTION_OPTIONAL_FIELDS = {"stage_speeds"}
STAGE_SPEED_NAMES = (
    "start",
    "transit",
    "approach",
    "lift",
    "place",
    "retreat",
)
_GRIPPER_FIELDS = {
    "mode",
    "open_value",
    "close_value",
    "speed",
    "hold_s",
    "max_parallel_start_skew_s",
}
_RECORD_FIELDS = {"directory", "scan_max_age_s"}
_MAX_TARGET_OFFSET_COMMON_XZ_M = 0.05
_FULL_TABLE_MODULE = None


class DualPenPickError(RuntimeError):
    """扫描、规划或双臂执行不满足安全约束。"""


def _load_full_table_module():
    global _FULL_TABLE_MODULE
    if _FULL_TABLE_MODULE is not None:
        return _FULL_TABLE_MODULE
    source = Path(__file__).with_name("dual_arm_full_table_pick.py")
    specification = importlib.util.spec_from_file_location(
        "robotac_arm_dual_pen_full_table_shared", source
    )
    if specification is None or specification.loader is None:
        raise DualPenPickError("无法加载全桌面几何接口")
    module = importlib.util.module_from_spec(specification)
    try:
        specification.loader.exec_module(module)
    except Exception as exc:
        raise DualPenPickError("加载全桌面几何接口失败：{}".format(exc)) from exc
    _FULL_TABLE_MODULE = module
    return module


def _yaml_module():
    try:
        import yaml
    except ImportError as exc:
        raise DualPenPickError("缺少PyYAML，无法读取双笔配置") from exc
    return yaml


def _strict_keys(value, expected, name, optional=()):
    if not isinstance(value, dict):
        raise DualPenPickError("{}必须是字典".format(name))
    missing = expected - set(value)
    if missing:
        raise DualPenPickError("{}缺少{}".format(name, sorted(missing)[0]))
    unknown = set(value) - expected - set(optional)
    if unknown:
        raise DualPenPickError("{}包含未知字段{}".format(name, sorted(unknown)[0]))


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise DualPenPickError("{}必须是有限数值".format(name))
    result = float(value)
    if not math.isfinite(result):
        raise DualPenPickError("{}必须是有限数值".format(name))
    return result


def _positive(value, name, allow_zero=False):
    result = _number(value, name)
    if result < 0.0 or (result == 0.0 and not allow_zero):
        relation = "非负" if allow_zero else "大于0"
        raise DualPenPickError("{}必须{}".format(name, relation))
    return result


def _vector3(value, name):
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or len(value) != 3
    ):
        raise DualPenPickError("{}必须包含三个有限数值".format(name))
    return [_number(item, "{}[{}]".format(name, index)) for index, item in enumerate(value)]


def _vector2(value, name):
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or len(value) != 2
    ):
        raise DualPenPickError("{}必须包含两个有限数值".format(name))
    return [_number(item, "{}[{}]".format(name, index)) for index, item in enumerate(value)]


def _absolute_path(value, name):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise DualPenPickError("{}必须是非空绝对路径".format(name))
    result = value.strip()
    if not PurePosixPath(result).is_absolute():
        raise DualPenPickError("{}必须是绝对路径".format(name))
    return result


def validate_config(value):
    """严格规范化双笔配置并返回深拷贝。"""

    _strict_keys(value, _TOP_LEVEL_FIELDS, "双笔配置")
    result = copy.deepcopy(value)
    if type(result["schema_version"]) is not int or result["schema_version"] != 1:
        raise DualPenPickError("schema_version必须为1")
    if result["status"] != "ready":
        raise DualPenPickError("status必须为ready")
    if result["common_frame"] != "screen_left_center_optical":
        raise DualPenPickError("common_frame必须为screen_left_center_optical")
    if result["table_plane_axes"] != ["x", "z"]:
        raise DualPenPickError("table_plane_axes必须为[x, z]")

    geometry = _load_full_table_module()
    try:
        result["table_polygon_common_m"] = geometry._polygon(
            result["table_polygon_common_m"], "table_polygon_common_m"
        )
        result["overlap_polygon_common_m"] = geometry._polygon(
            result["overlap_polygon_common_m"], "overlap_polygon_common_m"
        )
        geometry._validate_overlap_inside_table(
            result["overlap_polygon_common_m"],
            result["table_polygon_common_m"],
        )
    except Exception as exc:
        raise DualPenPickError(str(exc)) from exc

    arms = result["arms"]
    if not isinstance(arms, dict) or set(arms) != {"left", "right"}:
        raise DualPenPickError("arms必须且只能包含left和right")
    for side in ("left", "right"):
        arm = arms[side]
        _strict_keys(arm, _ARM_FIELDS, "arms.{}".format(side))
        arm["device"] = _absolute_path(arm["device"], "arms.{}.device".format(side))
        arm["grid"] = _absolute_path(arm["grid"], "arms.{}.grid".format(side))
        arm["handeye"] = _absolute_path(
            arm["handeye"], "arms.{}.handeye".format(side)
        )
        offset_name = "arms.{}.target_offset_common_xz_m".format(side)
        offset = _vector2(arm["target_offset_common_xz_m"], offset_name)
        if math.hypot(offset[0], offset[1]) > _MAX_TARGET_OFFSET_COMMON_XZ_M:
            raise DualPenPickError("{}模长不能超过0.05米".format(offset_name))
        arm["target_offset_common_xz_m"] = offset
        arm["pen_axis_reference_deg"] = _number(
            arm["pen_axis_reference_deg"],
            "arms.{}.pen_axis_reference_deg".format(side),
        )
        release = _positive(
            arm["release_depth_fraction"],
            "arms.{}.release_depth_fraction".format(side),
        )
        if release > 1.0:
            raise DualPenPickError(
                "arms.{}.release_depth_fraction不能大于1".format(side)
            )
        arm["release_depth_fraction"] = release

    _strict_keys(result["routing"], _ROUTING_FIELDS, "routing")
    routing = result["routing"]
    routing["min_parallel_target_separation_m"] = _positive(
        routing["min_parallel_target_separation_m"],
        "routing.min_parallel_target_separation_m",
    )
    routing["min_barycentric_margin"] = _positive(
        routing["min_barycentric_margin"],
        "routing.min_barycentric_margin",
        allow_zero=True,
    )
    if routing["tie_break_arm"] not in ("left", "right"):
        raise DualPenPickError("routing.tie_break_arm必须为left或right")
    if routing["same_side_policy"] != "relocation_required":
        raise DualPenPickError(
            "routing.same_side_policy必须为relocation_required"
        )

    _strict_keys(
        result["motion"],
        _MOTION_FIELDS,
        "motion",
        optional=_MOTION_OPTIONAL_FIELDS,
    )
    motion = result["motion"]
    for field in (
        "max_joint_step_deg",
        "joint_arrival_tolerance_deg",
        "stage_timeout_s",
        "max_abs_j6_correction_deg",
        "j6_limit_margin_deg",
        "start_tolerance_deg",
    ):
        motion[field] = _positive(motion[field], "motion.{}".format(field))
    if type(motion["speed"]) is not int or not 1 <= motion["speed"] <= 100:
        raise DualPenPickError("motion.speed必须是1..100的整数")
    if "stage_speeds" in motion:
        stage_speeds = motion["stage_speeds"]
        _strict_keys(stage_speeds, set(STAGE_SPEED_NAMES), "motion.stage_speeds")
        for stage, speed in stage_speeds.items():
            if type(speed) is not int or not 1 <= speed <= 100:
                raise DualPenPickError(
                    "motion.stage_speeds.{}必须是1..100的整数".format(stage)
                )

    _strict_keys(result["gripper"], _GRIPPER_FIELDS, "gripper")
    gripper = result["gripper"]
    if type(gripper["mode"]) is not int or gripper["mode"] < 0:
        raise DualPenPickError("gripper.mode必须是非负整数")
    for field in ("open_value", "close_value"):
        gripper[field] = _number(gripper[field], "gripper.{}".format(field))
        if not 0.0 <= gripper[field] <= 100.0:
            raise DualPenPickError("gripper.{}必须位于0..100".format(field))
        if not gripper[field].is_integer():
            raise DualPenPickError("gripper.{}必须是整数".format(field))
    if type(gripper["speed"]) is not int or not 1 <= gripper["speed"] <= 100:
        raise DualPenPickError("gripper.speed必须是1..100的整数")
    gripper["hold_s"] = _positive(gripper["hold_s"], "gripper.hold_s")
    if gripper["hold_s"] < 3.0:
        raise DualPenPickError("gripper.hold_s不能小于3秒")
    gripper["max_parallel_start_skew_s"] = _positive(
        gripper["max_parallel_start_skew_s"],
        "gripper.max_parallel_start_skew_s",
    )
    if gripper["max_parallel_start_skew_s"] > 0.2:
        raise DualPenPickError(
            "gripper.max_parallel_start_skew_s不能大于0.2秒"
        )

    _strict_keys(result["records"], _RECORD_FIELDS, "records")
    records = result["records"]
    records["directory"] = _absolute_path(
        records["directory"], "records.directory"
    )
    records["scan_max_age_s"] = _positive(
        records["scan_max_age_s"], "records.scan_max_age_s"
    )
    return result


def motion_speed(config, stage):
    """Return one validated stage speed, falling back to legacy speed."""

    if stage not in STAGE_SPEED_NAMES:
        raise DualPenPickError("未知运动速度阶段：{}".format(stage))
    motion = validate_config(config)["motion"]
    return motion.get("stage_speeds", {}).get(stage, motion["speed"])


def load_start_angles(path):
    """Load the full-task navigation start pose without loading robot runtime code."""

    source = Path(path)
    try:
        value = _yaml_module().safe_load(source.read_text(encoding="utf-8"))
    except (OSError, ValueError, _yaml_module().YAMLError) as exc:
        raise DualPenPickError("无法读取全任务起始姿态配置：{}".format(source)) from exc
    if not isinstance(value, dict) or not isinstance(value.get("start_angles_deg"), dict):
        raise DualPenPickError("全任务配置缺少start_angles_deg")
    start_angles = value["start_angles_deg"]
    if set(start_angles) != {"left", "right"}:
        raise DualPenPickError("start_angles_deg必须同时包含left和right")
    return {
        side: _angles(start_angles[side], "start_angles_deg.{}".format(side))
        for side in ("left", "right")
    }


def load_config(path):
    source = Path(path)
    try:
        value = _yaml_module().safe_load(source.read_text(encoding="utf-8"))
    except (OSError, ValueError, _yaml_module().YAMLError) as exc:
        raise DualPenPickError("无法读取双笔配置：{}".format(source)) from exc
    return validate_config(value)


def _captured_utc(scan, now=None, naive_timezone=None):
    if now is not None and (
        not isinstance(now, datetime) or now.tzinfo is None
    ):
        raise DualPenPickError("now必须是包含时区的datetime")
    field = "captured_utc" if "captured_utc" in scan else "created_at"
    value = scan.get(field)
    if not isinstance(value, str) or not value:
        raise DualPenPickError("扫描结果缺少有效时间字段")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        captured = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise DualPenPickError("扫描时间格式无效") from exc
    if captured.tzinfo is None:
        local_timezone = naive_timezone or datetime.now().astimezone().tzinfo
        if local_timezone is None or local_timezone.utcoffset(captured) is None:
            raise DualPenPickError("无法确定无时区扫描的机器人本地时区")
        captured = captured.replace(tzinfo=local_timezone)
    return captured.astimezone(timezone.utc).isoformat()


def _normalize_pen(pen, index):
    if not isinstance(pen, dict):
        raise DualPenPickError("pens[{}]必须是字典".format(index))
    result = copy.deepcopy(pen)
    center = _vector3(
        result.get("center_common_m"), "pens[{}].center_common_m".format(index)
    )
    grasp = _vector3(
        result.get("grasp_center_common_m", center),
        "pens[{}].grasp_center_common_m".format(index),
    )
    axis = _vector3(
        result.get("axis_common_unit"), "pens[{}].axis_common_unit".format(index)
    )
    magnitude = math.sqrt(sum(item * item for item in axis))
    if magnitude <= 1e-9:
        raise DualPenPickError("pens[{}].axis_common_unit长度为零".format(index))
    axis = [item / magnitude for item in axis]
    if math.hypot(axis[0], axis[2]) <= 1e-9:
        raise DualPenPickError("pens[{}]笔轴在桌面平面投影为零".format(index))
    confidence = _number(
        result.get("confidence"), "pens[{}].confidence".format(index)
    )
    if not 0.0 <= confidence <= 1.0:
        raise DualPenPickError("pens[{}].confidence必须位于0..1".format(index))
    result["center_common_m"] = center
    result["grasp_center_common_m"] = grasp
    result["axis_common_unit"] = axis
    result["confidence"] = confidence
    return result


def normalize_scan_targets(scan, now=None):
    """把一个多笔扫描拆成确定顺序的单笔规划快照。"""

    if not isinstance(scan, dict):
        raise DualPenPickError("扫描结果必须是JSON字典")
    if type(scan.get("version")) is not int or scan.get("version") != 1:
        raise DualPenPickError("扫描结果version必须为1")
    if scan.get("coordinate_frame") != "screen_left_center_optical":
        raise DualPenPickError(
            "coordinate_frame必须为screen_left_center_optical"
        )
    pens = scan.get("pens")
    pen_count = scan.get("pen_count")
    if type(pen_count) is not int or pen_count < 0 or not isinstance(pens, list):
        raise DualPenPickError("pen_count必须与pens列表一致")
    if pen_count != len(pens):
        raise DualPenPickError("pen_count与pens长度矛盾")
    captured = _captured_utc(scan, now)
    normalized_pens = [_normalize_pen(pen, index) for index, pen in enumerate(pens)]
    ordered = sorted(
        normalized_pens,
        key=lambda pen: (
            round(pen["grasp_center_common_m"][0], 9),
            round(pen["grasp_center_common_m"][2], 9),
            -pen["confidence"],
        ),
    )
    targets = []
    for index, pen in enumerate(ordered, 1):
        snapshot = copy.deepcopy(scan)
        snapshot["version"] = 1
        snapshot["view"] = "center"
        snapshot["coordinate_frame"] = "screen_left_center_optical"
        snapshot["captured_utc"] = captured
        snapshot["pen_count"] = 1
        snapshot["pens"] = [copy.deepcopy(pen)]
        targets.append(
            {
                "target_id": "P{:02d}".format(index),
                "snapshot": snapshot,
                "center_common_m": list(pen["grasp_center_common_m"]),
                "axis_common_unit": list(pen["axis_common_unit"]),
                "confidence": pen["confidence"],
            }
        )
    return tuple(targets)


def axis_angle_deg(axis):
    """返回笔轴在公共坐标桌面x,z平面的角度。"""

    values = _vector3(axis, "axis_common_unit")
    if math.hypot(values[0], values[2]) <= 1e-9:
        raise DualPenPickError("笔轴在桌面平面的投影长度为零")
    return math.degrees(math.atan2(values[2], values[0]))


def undirected_delta_deg(target_deg, actual_deg):
    """计算无向笔轴所需的最小等价腕部旋转。"""

    target = _number(target_deg, "target_deg")
    actual = _number(actual_deg, "actual_deg")
    return (target - actual + 90.0) % 180.0 - 90.0


def _angles(value, name):
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or len(value) != 6
    ):
        raise DualPenPickError("{}必须包含六个有限关节角".format(name))
    return [_number(item, "{}[{}]".format(name, index)) for index, item in enumerate(value)]


def _joint_limits(value):
    if not isinstance(value, Sequence) or len(value) != 6:
        raise DualPenPickError("规划结果缺少六关节限位")
    result = []
    for index, limits in enumerate(value):
        if not isinstance(limits, Sequence) or len(limits) != 2:
            raise DualPenPickError("J{}限位必须包含上下界".format(index + 1))
        lower = _number(limits[0], "J{}下限".format(index + 1))
        upper = _number(limits[1], "J{}上限".format(index + 1))
        if lower >= upper:
            raise DualPenPickError("J{}限位上下界无效".format(index + 1))
        result.append([lower, upper])
    return result


def _interpolate_waypoint(first, second, fraction, stage):
    result = copy.deepcopy(first)
    result["stage"] = stage
    first_angles = _angles(first.get("angles_deg"), "{}起点".format(stage))
    second_angles = _angles(second.get("angles_deg"), "{}终点".format(stage))
    result["angles_deg"] = [
        start + float(fraction) * (end - start)
        for start, end in zip(first_angles, second_angles)
    ]
    first_coords = first.get("sample_coords_mm_deg")
    second_coords = second.get("sample_coords_mm_deg")
    if (
        isinstance(first_coords, Sequence)
        and isinstance(second_coords, Sequence)
        and len(first_coords) == len(second_coords)
    ):
        result["sample_coords_mm_deg"] = [
            _number(start, "{}坐标起点".format(stage))
            + float(fraction)
            * (
                _number(end, "{}坐标终点".format(stage))
                - _number(start, "{}坐标起点".format(stage))
            )
            for start, end in zip(first_coords, second_coords)
        ]
    return result


def apply_j6_correction(plan, axis, arm_config, motion_config):
    """按实测笔轴基准修正工作区路点的J6，并生成浅释放点。"""

    if not isinstance(plan, dict):
        raise DualPenPickError("动态规划结果必须是字典")
    if not isinstance(arm_config, dict) or not isinstance(motion_config, dict):
        raise DualPenPickError("J6修正需要机械臂和运动配置")
    primary_correction = undirected_delta_deg(
        arm_config.get("pen_axis_reference_deg"), axis_angle_deg(axis)
    )
    maximum = _positive(
        motion_config.get("max_abs_j6_correction_deg"),
        "motion.max_abs_j6_correction_deg",
    )
    limit_margin = _positive(
        motion_config.get("j6_limit_margin_deg"),
        "motion.j6_limit_margin_deg",
    )
    result = copy.deepcopy(plan)
    waypoints = result.get("joint_waypoints")
    if not isinstance(waypoints, dict):
        raise DualPenPickError("动态规划结果缺少joint_waypoints")
    required = {
        "safe_transfer",
        "hover",
        "grasp",
        "lift",
        "taught_grasp",
        "taught_lift",
    }
    missing = required - set(waypoints)
    if missing:
        raise DualPenPickError("动态规划结果缺少{}路点".format(sorted(missing)[0]))
    release_fraction = _positive(
        arm_config.get("release_depth_fraction"),
        "release_depth_fraction",
    )
    if release_fraction > 1.0:
        raise DualPenPickError("release_depth_fraction不能大于1")
    waypoints["release"] = _interpolate_waypoint(
        waypoints["hover"], waypoints["grasp"], release_fraction, "release"
    )
    limits = _joint_limits(result.get("joint_limits_deg"))
    working_stages = (
        "hover",
        "grasp",
        "lift",
        "taught_grasp",
        "taught_lift",
        "release",
    )
    base_angles = {
        stage: _angles(waypoints[stage].get("angles_deg"), stage)
        for stage in working_stages
    }
    safe_j6 = _angles(
        waypoints["safe_transfer"].get("angles_deg"), "safe_transfer"
    )[5]
    lower, upper = limits[5]
    safe_lower = lower + limit_margin
    safe_upper = upper - limit_margin
    if safe_lower > safe_upper:
        raise DualPenPickError("J6软件限位余量大于关节可用范围")
    candidates = []
    for correction in (
        primary_correction - 180.0,
        primary_correction,
        primary_correction + 180.0,
    ):
        if abs(correction) > maximum + 1e-9:
            continue
        corrected_j6 = {
            stage: angles[5] + correction
            for stage, angles in base_angles.items()
        }
        if any(
            not safe_lower <= value <= safe_upper
            for value in corrected_j6.values()
        ):
            continue
        score = (
            abs(corrected_j6["hover"] - safe_j6),
            abs(correction),
            correction,
        )
        candidates.append((score, correction, corrected_j6))
    if not candidates:
        raise DualPenPickError(
            "没有满足修正上限{:.2f}度和J6软件限位[{:.2f}, {:.2f}]的等价腕姿".format(
                maximum, safe_lower, safe_upper
            )
        )
    _score, correction, corrected_j6 = min(candidates, key=lambda item: item[0])
    for stage in working_stages:
        angles = base_angles[stage]
        angles[5] = corrected_j6[stage]
        waypoints[stage]["angles_deg"] = angles
    result["pen_axis_policy"] = "wrist_aligned_from_common_xz"
    result["pen_axis_common_unit"] = _vector3(axis, "axis_common_unit")
    result["j6_correction_deg"] = correction
    return {"plan": result, "j6_correction_deg": correction}


def _validated_margin(plan):
    if not isinstance(plan, dict):
        raise DualPenPickError("动态规划结果必须是字典")
    weights = plan.get("barycentric_weights")
    if not isinstance(weights, Sequence) or len(weights) != 3:
        raise DualPenPickError("动态规划结果缺少三个重心权重")
    normalized = [
        _number(value, "barycentric_weights[{}]".format(index))
        for index, value in enumerate(weights)
    ]
    if any(value < -1e-9 or value > 1.0 + 1e-9 for value in normalized):
        raise DualPenPickError("动态规划结果包含网格外重心权重")
    if abs(sum(normalized) - 1.0) > 1e-6:
        raise DualPenPickError("动态规划结果重心权重之和必须为1")
    return max(0.0, min(normalized))


def _offset_planning_snapshot(snapshot, offset_common_xz_m):
    result = copy.deepcopy(snapshot)
    pens = result.get("pens") if isinstance(result, dict) else None
    if not isinstance(pens, list) or len(pens) != 1 or not isinstance(pens[0], dict):
        raise DualPenPickError("候选规划快照必须恰好包含一支笔")
    offset = _vector2(offset_common_xz_m, "target_offset_common_xz_m")
    for field in ("center_common_m", "grasp_center_common_m"):
        point = _vector3(pens[0].get(field), field)
        point[0] += offset[0]
        point[2] += offset[1]
        pens[0][field] = point
    return result


def build_candidate_matrix(targets, config, planner_fn):
    """独立尝试每个目标的左右臂计划，不让单侧失败隐藏另一侧。"""

    if not callable(planner_fn):
        raise DualPenPickError("planner_fn必须可调用")
    normalized_config = validate_config(config)
    matrix = {}
    for target in targets:
        if not isinstance(target, dict) or not isinstance(target.get("target_id"), str):
            raise DualPenPickError("规范化目标格式无效")
        target_id = target["target_id"]
        matrix[target_id] = {}
        for side in ("left", "right"):
            arm_config = copy.deepcopy(normalized_config["arms"][side])
            offset = list(arm_config["target_offset_common_xz_m"])
            planning_target = [
                float(target["center_common_m"][0]) + offset[0],
                float(target["center_common_m"][2]) + offset[1],
            ]
            try:
                plan = planner_fn(
                    side,
                    _offset_planning_snapshot(target["snapshot"], offset),
                    arm_config,
                )
                if not isinstance(plan, dict) or plan.get("arm") != side:
                    raise DualPenPickError("{}臂规划结果arm字段不匹配".format(side))
                margin = _validated_margin(plan)
                if margin < normalized_config["routing"]["min_barycentric_margin"]:
                    raise DualPenPickError(
                        "{}臂可达裕量{:.6f}低于门限".format(side, margin)
                    )
                corrected = apply_j6_correction(
                    plan,
                    target["axis_common_unit"],
                    normalized_config["arms"][side],
                    normalized_config["motion"],
                )
                matrix[target_id][side] = {
                    "reachable": True,
                    "plan": corrected["plan"],
                    "margin": margin,
                    "j6_correction_deg": corrected["j6_correction_deg"],
                    "reason": "reachable",
                    "target_common_xz_m": [
                        float(target["center_common_m"][0]),
                        float(target["center_common_m"][2]),
                    ],
                    "target_offset_common_xz_m": offset,
                    "planning_target_common_xz_m": planning_target,
                }
            except Exception as exc:
                matrix[target_id][side] = {
                    "reachable": False,
                    "plan": None,
                    "margin": None,
                    "j6_correction_deg": None,
                    "reason": str(exc),
                    "target_common_xz_m": [
                        float(target["center_common_m"][0]),
                        float(target["center_common_m"][2]),
                    ],
                    "target_offset_common_xz_m": offset,
                    "planning_target_common_xz_m": planning_target,
                }
    return matrix


def _candidate_reachable(matrix, target_id, side):
    try:
        candidate = matrix[target_id][side]
    except (KeyError, TypeError) as exc:
        raise DualPenPickError(
            "候选矩阵缺少{}.{}".format(target_id, side)
        ) from exc
    if not isinstance(candidate, dict) or type(candidate.get("reachable")) is not bool:
        raise DualPenPickError("候选矩阵{}.{}格式无效".format(target_id, side))
    if candidate["reachable"]:
        margin = _number(candidate.get("margin"), "{}.{}.margin".format(target_id, side))
        if margin < 0.0:
            raise DualPenPickError("候选可达裕量不能为负")
    return candidate


def _candidate_reason_summary(targets, matrix):
    details = []
    for target in targets:
        target_id = target["target_id"]
        arm_details = []
        for side in ("left", "right"):
            candidate = _candidate_reachable(matrix, target_id, side)
            reason = (
                "reachable"
                if candidate["reachable"]
                else str(candidate.get("reason") or "unknown rejection").replace("\n", " ")
            )
            arm_details.append("{}={}".format(side, reason))
        details.append("{}[{}]".format(target_id, ", ".join(arm_details)))
    return "; ".join(details)


def _target_xz(target):
    if not isinstance(target, dict):
        raise DualPenPickError("规范化目标必须是字典")
    center = _vector3(target.get("center_common_m"), "center_common_m")
    return [center[0], center[2]]


def _target_distance(first, second):
    return math.hypot(first[0] - second[0], first[1] - second[1])


def select_assignment(targets, matrix, config):
    """按可达裕量、目标距离和稳定次序选择执行模式。"""

    normalized_config = validate_config(config)
    ordered_targets = tuple(targets)
    if not ordered_targets:
        raise DualPenPickError("扫描中没有可分配的有效笔")
    target_by_id = {}
    for target in ordered_targets:
        target_id = target.get("target_id") if isinstance(target, dict) else None
        if not isinstance(target_id, str) or not target_id:
            raise DualPenPickError("规范化目标缺少target_id")
        if target_id in target_by_id:
            raise DualPenPickError("规范化目标target_id重复")
        _target_xz(target)
        target_by_id[target_id] = target

    if len(ordered_targets) == 1:
        target = ordered_targets[0]
        target_id = target["target_id"]
        reachable = []
        for side in ("left", "right"):
            candidate = _candidate_reachable(matrix, target_id, side)
            if candidate["reachable"]:
                reachable.append((side, candidate))
        if not reachable:
            raise DualPenPickError(
                "唯一目标不在任一机械臂已验证网格内；候选详情：{}".format(
                    _candidate_reason_summary(ordered_targets, matrix)
                )
            )
        tie_break = normalized_config["routing"]["tie_break_arm"]
        reachable.sort(
            key=lambda item: (
                float(item[1]["margin"]),
                1 if item[0] == tie_break else 0,
            ),
            reverse=True,
        )
        side, candidate = reachable[0]
        return {
            "mode": "single",
            "assignments": [
                {
                    "arm": side,
                    "target_id": target_id,
                    "candidate": copy.deepcopy(candidate),
                }
            ],
            "unselected": [],
            "reason": "single_larger_margin_{}".format(side),
            "safety": {
                "target_separation_m": None,
                "both_in_overlap": False,
            },
        }

    geometry = _load_full_table_module()
    overlap_polygon = normalized_config["overlap_polygon_common_m"]
    overlap_x_min = min(point[0] for point in overlap_polygon)
    overlap_x_max = max(point[0] for point in overlap_polygon)
    indexed = list(enumerate(ordered_targets))
    pairs = []
    crossed_pair_seen = False
    for left_index, left_target in indexed:
        left_id = left_target["target_id"]
        left_candidate = _candidate_reachable(matrix, left_id, "left")
        if not left_candidate["reachable"]:
            continue
        for right_index, right_target in indexed:
            if right_index == left_index:
                continue
            right_id = right_target["target_id"]
            right_candidate = _candidate_reachable(matrix, right_id, "right")
            if not right_candidate["reachable"]:
                continue
            left_xz = _target_xz(left_target)
            right_xz = _target_xz(right_target)
            if left_xz[0] > overlap_x_max or right_xz[0] < overlap_x_min:
                crossed_pair_seen = True
                continue
            left_in_overlap = bool(
                geometry._point_in_polygon(left_xz, overlap_polygon)
            )
            right_in_overlap = bool(
                geometry._point_in_polygon(right_xz, overlap_polygon)
            )
            distance = _target_distance(left_xz, right_xz)
            score = (
                min(float(left_candidate["margin"]), float(right_candidate["margin"])),
                distance,
                float(left_candidate["margin"]) + float(right_candidate["margin"]),
                -left_index,
                -right_index,
            )
            pairs.append(
                {
                    "score": score,
                    "left_index": left_index,
                    "right_index": right_index,
                    "left_target": left_target,
                    "right_target": right_target,
                    "left_candidate": left_candidate,
                    "right_candidate": right_candidate,
                    "distance": distance,
                    "both_in_overlap": left_in_overlap and right_in_overlap,
                    "any_in_overlap": left_in_overlap or right_in_overlap,
                }
            )

    if not pairs:
        same_side_options = []
        for side_index, side in enumerate(("left", "right")):
            reachable_targets = []
            for index, target in indexed:
                candidate = _candidate_reachable(matrix, target["target_id"], side)
                if candidate["reachable"]:
                    reachable_targets.append((float(candidate["margin"]), -index, target))
            if len(reachable_targets) >= 2:
                reachable_targets.sort(reverse=True, key=lambda item: (item[0], item[1]))
                same_side_options.append(
                    (
                        reachable_targets[0][0] + reachable_targets[1][0],
                        -side_index,
                        side,
                        reachable_targets[:2],
                    )
                )
        if not same_side_options:
            if crossed_pair_seen:
                raise DualPenPickError("候选只能形成跨越左右安全分区的交叉分配")
            raise DualPenPickError(
                "无法形成左右臂各一支或同侧两支的有效组合；候选详情：{}".format(
                    _candidate_reason_summary(ordered_targets, matrix)
                )
            )
        same_side_options.sort(reverse=True, key=lambda item: (item[0], item[1]))
        _score, _order, source_side, selected = same_side_options[0]
        selected_ids = [item[2]["target_id"] for item in selected]
        return {
            "mode": "relocation_required",
            "assignments": [],
            "source_arm": source_side,
            "relocation_target_ids": selected_ids,
            "relocation_candidates": [
                {
                    "target_id": item[2]["target_id"],
                    "candidate": copy.deepcopy(
                        _candidate_reachable(
                            matrix, item[2]["target_id"], source_side
                        )
                    ),
                }
                for item in selected
            ],
            "unselected": [
                {"target_id": target["target_id"], "reason": "not_selected_for_relocation"}
                for target in ordered_targets
                if target["target_id"] not in selected_ids
            ],
            "reason": "same_side_only_{}_requires_relocation".format(source_side),
            "safety": {
                "target_separation_m": None,
                "both_in_overlap": False,
            },
        }

    selected_pair = max(pairs, key=lambda item: item["score"])
    selected_ids = {
        selected_pair["left_target"]["target_id"],
        selected_pair["right_target"]["target_id"],
    }
    distance_safe = (
        selected_pair["distance"]
        >= normalized_config["routing"]["min_parallel_target_separation_m"]
    )
    parallel = distance_safe and not selected_pair["any_in_overlap"]
    if parallel:
        mode = "parallel"
        reason = "safe_separation_and_distinct_work_regions"
    else:
        mode = "sequential"
        reasons = []
        if not distance_safe:
            reasons.append("distance_below_parallel_threshold")
        if selected_pair["any_in_overlap"]:
            reasons.append("target_in_overlap")
        reason = "sequential_" + "_and_".join(reasons)
    return {
        "mode": mode,
        "assignments": [
            {
                "arm": "left",
                "target_id": selected_pair["left_target"]["target_id"],
                "candidate": copy.deepcopy(selected_pair["left_candidate"]),
            },
            {
                "arm": "right",
                "target_id": selected_pair["right_target"]["target_id"],
                "candidate": copy.deepcopy(selected_pair["right_candidate"]),
            },
        ],
        "unselected": [
            {"target_id": target["target_id"], "reason": "lower_pair_score"}
            for target in ordered_targets
            if target["target_id"] not in selected_ids
        ],
        "reason": reason,
        "safety": {
            "target_separation_m": selected_pair["distance"],
            "both_in_overlap": selected_pair["both_in_overlap"],
            "any_in_overlap": selected_pair["any_in_overlap"],
        },
    }


def _canonical_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_json(value):
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _with_plan_id(value):
    result = copy.deepcopy(value)
    result.pop("plan_id", None)
    result["plan_id"] = _sha256_json(result)
    return result


def _parse_utc(value, name):
    if not isinstance(value, str) or not value:
        raise DualPenPickError("{}必须是有效时间".format(name))
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise DualPenPickError("{}格式无效".format(name)) from exc
    if parsed.tzinfo is None:
        raise DualPenPickError("{}必须包含时区".format(name))
    return parsed.astimezone(timezone.utc)


def build_coordinated_plan(scan, config, planner_fn, now=None):
    """生成带内容哈希的不可变多笔协调计划。"""

    normalized_config = validate_config(config)
    reference = now or datetime.now(timezone.utc)
    if not isinstance(reference, datetime) or reference.tzinfo is None:
        raise DualPenPickError("now必须是包含时区的datetime")
    captured_text = _captured_utc(scan, reference)
    captured = _parse_utc(captured_text, "scan_captured_utc")
    age = (reference.astimezone(timezone.utc) - captured).total_seconds()
    if age < -1.0:
        raise DualPenPickError("扫描时间位于未来")
    maximum_age = normalized_config["records"]["scan_max_age_s"]
    if age > maximum_age:
        raise DualPenPickError(
            "扫描已过期：{:.1f}秒，允许{:.1f}秒".format(age, maximum_age)
        )
    targets = normalize_scan_targets(scan, now=reference)
    matrix = build_candidate_matrix(targets, normalized_config, planner_fn)
    assignment = select_assignment(targets, matrix, normalized_config)
    plan = {
        "version": 1,
        "created_utc": reference.astimezone(timezone.utc).isoformat(),
        "scan_captured_utc": captured_text,
        "scan_age_s_at_plan": max(0.0, age),
        "scan_max_age_s": maximum_age,
        "scan_sha256": _sha256_json(scan),
        "config_sha256": _sha256_json(normalized_config),
        "motion": copy.deepcopy(normalized_config["motion"]),
        "gripper": copy.deepcopy(normalized_config["gripper"]),
        "mode": assignment["mode"],
        "assignments": copy.deepcopy(assignment["assignments"]),
        "unselected": copy.deepcopy(assignment["unselected"]),
        "reason": assignment["reason"],
        "safety": copy.deepcopy(assignment["safety"]),
        "targets": [
            {
                "target_id": target["target_id"],
                "center_common_m": list(target["center_common_m"]),
                "axis_common_unit": list(target["axis_common_unit"]),
                "confidence": target["confidence"],
            }
            for target in targets
        ],
    }
    if assignment["mode"] == "relocation_required":
        plan["source_arm"] = assignment["source_arm"]
        plan["relocation_target_ids"] = list(
            assignment["relocation_target_ids"]
        )
        plan["relocation_candidates"] = copy.deepcopy(
            assignment["relocation_candidates"]
        )
    plan = _with_plan_id(plan)
    validate_executable_plan(plan)
    return plan


def _validate_plan_id(plan):
    if not isinstance(plan, dict):
        raise DualPenPickError("计划文件顶层必须是字典")
    plan_id = plan.get("plan_id")
    if not isinstance(plan_id, str) or len(plan_id) != 64:
        raise DualPenPickError("计划缺少有效plan_id")
    payload = copy.deepcopy(plan)
    payload.pop("plan_id", None)
    expected = _sha256_json(payload)
    if plan_id != expected:
        raise DualPenPickError("计划内容哈希与plan_id不一致")
    return plan_id


def _atomic_write_json(path, value):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(destination.parent),
            prefix=".{}-".format(destination.name),
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, str(destination))
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
    return destination


def write_plan_atomic(plan, directory):
    plan_id = _validate_plan_id(plan)
    destination = Path(directory) / "dual_pen_plan_{}.json".format(plan_id[:16])
    return _atomic_write_json(destination, plan)


def validate_executable_plan(plan):
    """在打开串口前复核模式、分配和所有可执行关节路点。"""

    _validate_plan_id(plan)
    if plan.get("version") != 1:
        raise DualPenPickError("计划version必须为1")
    mode = plan.get("mode")
    if mode not in ("single", "parallel", "sequential", "relocation_required"):
        raise DualPenPickError("计划模式无效")
    assignments = plan.get("assignments")
    if not isinstance(assignments, list):
        raise DualPenPickError("计划assignments必须是列表")
    if mode == "relocation_required":
        if assignments:
            raise DualPenPickError("跨区计划不得包含可执行分配")
        source_arm = plan.get("source_arm")
        if source_arm not in ("left", "right"):
            raise DualPenPickError("跨区计划source_arm必须为left或right")
        target_ids = plan.get("relocation_target_ids")
        candidates = plan.get("relocation_candidates")
        if (
            not isinstance(target_ids, list)
            or len(target_ids) != 2
            or len(set(target_ids)) != 2
        ):
            raise DualPenPickError("跨区计划必须包含两个唯一目标ID")
        if not isinstance(candidates, list) or len(candidates) != 2:
            raise DualPenPickError("跨区计划必须包含两个源臂候选")
        candidate_ids = []
        executable_entries = []
        for item in candidates:
            if not isinstance(item, dict):
                raise DualPenPickError("跨区候选必须为字典")
            target_id = item.get("target_id")
            if not isinstance(target_id, str) or not target_id:
                raise DualPenPickError("跨区候选缺少目标ID")
            candidate_ids.append(target_id)
            executable_entries.append(
                {"arm": source_arm, "candidate": item.get("candidate")}
            )
        if len(set(candidate_ids)) != 2 or set(candidate_ids) != set(target_ids):
            raise DualPenPickError("跨区候选目标与搬运目标ID不一致")
    else:
        expected_count = 1 if mode == "single" else 2
        if len(assignments) != expected_count:
            raise DualPenPickError(
                "{}模式必须包含{}条机械臂分配".format(mode, expected_count)
            )
        sides = [
            item.get("arm") if isinstance(item, dict) else None
            for item in assignments
        ]
        if any(side not in ("left", "right") for side in sides) or len(
            set(sides)
        ) != len(sides):
            raise DualPenPickError("计划机械臂分配无效或重复")
        if mode in ("parallel", "sequential") and set(sides) != {
            "left",
            "right",
        }:
            raise DualPenPickError("双臂计划必须同时包含left和right")
        executable_entries = assignments

    maximum_correction = _positive(
        plan.get("motion", {}).get("max_abs_j6_correction_deg"),
        "motion.max_abs_j6_correction_deg",
    )
    j6_limit_margin = _positive(
        plan.get("motion", {}).get("j6_limit_margin_deg"),
        "motion.j6_limit_margin_deg",
    )
    required_stages = ("safe_transfer", "hover", "grasp", "lift", "release")
    for assignment in executable_entries:
        side = assignment["arm"]
        candidate = assignment.get("candidate")
        if not isinstance(candidate, dict) or candidate.get("reachable") is not True:
            raise DualPenPickError("{}臂分配不是可执行候选".format(side))
        arm_plan = candidate.get("plan")
        if not isinstance(arm_plan, dict) or arm_plan.get("arm") != side:
            raise DualPenPickError("{}臂候选计划arm字段不匹配".format(side))
        limits = _joint_limits(arm_plan.get("joint_limits_deg"))
        waypoints = arm_plan.get("joint_waypoints")
        if not isinstance(waypoints, dict):
            raise DualPenPickError("{}臂候选计划缺少joint_waypoints".format(side))
        correction = _number(
            arm_plan.get("j6_correction_deg"),
            "{}.j6_correction_deg".format(side),
        )
        if abs(correction) > maximum_correction + 1e-9:
            raise DualPenPickError("{}臂J6修正超出计划限制".format(side))
        for stage in required_stages:
            waypoint = waypoints.get(stage)
            if not isinstance(waypoint, dict):
                raise DualPenPickError("{}臂计划缺少{}路点".format(side, stage))
            angles = _angles(waypoint.get("angles_deg"), "{}.{}".format(side, stage))
            for joint_index, (angle, bounds) in enumerate(zip(angles, limits), 1):
                lower, upper = bounds
                if not lower <= angle <= upper:
                    raise DualPenPickError(
                        "{}臂{} J{}={:.2f}超出限位[{:.2f}, {:.2f}]".format(
                            side, stage, joint_index, angle, lower, upper
                        )
                    )
                if joint_index == 6 and not (
                    lower + j6_limit_margin
                    <= angle
                    <= upper - j6_limit_margin
                ):
                    raise DualPenPickError(
                        "{}臂{} J6={:.2f}超出J6软件限位[{:.2f}, {:.2f}]".format(
                            side,
                            stage,
                            angle,
                            lower + j6_limit_margin,
                            upper - j6_limit_margin,
                        )
                    )
    return plan


def load_plan(path, config, scan_path=None):
    source = Path(path)
    try:
        plan = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DualPenPickError("无法读取计划：{}".format(source)) from exc
    _validate_plan_id(plan)
    normalized_config = validate_config(config)
    if plan.get("config_sha256") != _sha256_json(normalized_config):
        raise DualPenPickError("当前配置与生成计划时的配置不一致")
    validate_executable_plan(plan)
    if scan_path is not None:
        try:
            scan = json.loads(Path(scan_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DualPenPickError("无法读取待核对扫描：{}".format(scan_path)) from exc
        if plan.get("scan_sha256") != _sha256_json(scan):
            raise DualPenPickError("扫描内容与计划记录的哈希不一致")
    return plan


def append_stage_record(plan_path, stage_record):
    source = Path(plan_path)
    try:
        plan = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DualPenPickError("无法读取阶段对应计划") from exc
    plan_id = _validate_plan_id(plan)
    if not isinstance(stage_record, dict) or stage_record.get("plan_id") != plan_id:
        raise DualPenPickError("阶段记录plan_id与计划不一致")
    command = stage_record.get("command")
    if not isinstance(command, str) or not command:
        raise DualPenPickError("阶段记录缺少command")
    run_directory = source.parent.parent / "runs" / plan_id
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = run_directory / "{}_{}.json".format(command, stamp)
    return _atomic_write_json(destination, stage_record)


def _latest_passed_record(records, plan_id):
    latest = None
    for record in records:
        if not isinstance(record, dict):
            raise DualPenPickError("阶段记录必须是字典")
        if record.get("plan_id") != plan_id:
            raise DualPenPickError("阶段记录包含其他plan_id")
        if record.get("result") == "passed":
            latest = record
    return latest


def validate_stage_transition(plan, records, command, actual_angles, now=None):
    """确认命令、历史阶段和实际关节起点完全一致。"""

    if not isinstance(plan, dict) or not isinstance(plan.get("plan_id"), str):
        raise DualPenPickError("计划缺少plan_id")
    if plan.get("mode") == "relocation_required":
        raise DualPenPickError("该计划需要第二阶段跨区转移，禁止机械臂运动")
    if command not in ("hover", "grasp", "release", "retreat"):
        raise DualPenPickError("未知阶段命令：{}".format(command))
    assignments = plan.get("assignments")
    if not isinstance(assignments, list) or not assignments:
        raise DualPenPickError("计划没有可执行机械臂分配")
    latest = _latest_passed_record(records, plan["plan_id"])
    if command == "hover":
        if latest is None:
            expected_stages = {
                assignment["arm"]: "safe_transfer" for assignment in assignments
            }
            reference = now or datetime.now(timezone.utc)
            captured = _parse_utc(plan.get("scan_captured_utc"), "scan_captured_utc")
            age = (reference.astimezone(timezone.utc) - captured).total_seconds()
            if age > _positive(plan.get("scan_max_age_s"), "scan_max_age_s"):
                raise DualPenPickError("进入hover前扫描已过期")
        elif latest.get("command") == "approach_check":
            retreat_stage = (
                "safe_transfer"
                if plan.get("mode") == "sequential"
                else "grasp"
            )
            expected_stages = {
                assignment["arm"]: retreat_stage for assignment in assignments
            }
        else:
            raise DualPenPickError("hover只允许首次进入或从空载抓取高度撤回")
    elif command == "grasp":
        if latest is None or latest.get("command") != "hover":
            raise DualPenPickError("grasp要求最近成功阶段为hover")
        if plan.get("mode") == "sequential":
            stages = latest.get("final_stages")
            if not isinstance(stages, dict):
                raise DualPenPickError("分时hover记录缺少final_stages")
            expected_stages = {
                assignment["arm"]: stages.get(assignment["arm"])
                for assignment in assignments
            }
            if expected_stages != {"left": "hover", "right": "safe_transfer"}:
                raise DualPenPickError("分时grasp要求左臂hover且右臂safe_transfer")
        else:
            if latest.get("final_stage") != "hover":
                raise DualPenPickError("grasp要求最近成功阶段停在hover")
            expected_stages = {
                assignment["arm"]: "hover" for assignment in assignments
            }
    elif command == "release":
        if latest is None or latest.get("command") != "grasp" or latest.get("final_stage") != "lift":
            raise DualPenPickError("release要求最近成功阶段为grasp/lift")
        expected_stages = {
            assignment["arm"]: "lift" for assignment in assignments
        }
    else:
        if latest is None:
            raise DualPenPickError("retreat要求存在成功的空载阶段记录")
        if latest.get("command") == "grasp" or latest.get("final_stage") == "lift":
            raise DualPenPickError("持笔状态禁止执行retreat，请先安全释放")
        if latest.get("command") not in ("hover", "approach_check", "release"):
            raise DualPenPickError("retreat只允许从空载hover、approach_check或release撤回")
        recorded_stages = latest.get("final_stages")
        if isinstance(recorded_stages, dict):
            expected_stages = {
                assignment["arm"]: recorded_stages.get(assignment["arm"])
                for assignment in assignments
            }
        else:
            final_stage = latest.get("final_stage")
            expected_stages = {
                assignment["arm"]: final_stage for assignment in assignments
            }
        if any(
            stage not in ("safe_transfer", "hover", "grasp")
            for stage in expected_stages.values()
        ):
            raise DualPenPickError("retreat阶段记录不是已知空载姿态")

    if not isinstance(actual_angles, dict):
        raise DualPenPickError("实际关节反馈必须按机械臂提供")
    tolerance = _positive(
        plan.get("motion", {}).get("start_tolerance_deg"),
        "motion.start_tolerance_deg",
    )
    for assignment in assignments:
        side = assignment.get("arm")
        expected_stage = expected_stages.get(side)
        if expected_stage not in (
            "safe_transfer",
            "hover",
            "grasp",
            "lift",
        ):
            raise DualPenPickError("{}阶段记录缺少有效最终姿态".format(side))
        try:
            expected = _angles(
                assignment["candidate"]["plan"]["joint_waypoints"][expected_stage][
                    "angles_deg"
                ],
                "{}期望起点".format(side),
            )
        except (KeyError, TypeError) as exc:
            raise DualPenPickError("{}计划缺少{}路点".format(side, expected_stage)) from exc
        actual = _angles(actual_angles.get(side), "{}实际起点".format(side))
        maximum_error = max(abs(value - target) for value, target in zip(actual, expected))
        if maximum_error > tolerance:
            raise DualPenPickError(
                "{}实际起点偏离{}：最大误差{:.2f}度".format(
                    side, expected_stage, maximum_error
                )
            )
    return expected_stages


def segment_angles(start, target, max_joint_step_deg):
    """按最大单关节变化量把六关节目标线性分段。"""

    first = _angles(start, "分段起点")
    final = _angles(target, "分段终点")
    maximum_step = _positive(max_joint_step_deg, "max_joint_step_deg")
    maximum_delta = max(abs(end - begin) for begin, end in zip(first, final))
    if maximum_delta <= 1e-9:
        return ()
    count = int(math.ceil(maximum_delta / maximum_step))
    return tuple(
        [
            begin + (float(index) / count) * (end - begin)
            for begin, end in zip(first, final)
        ]
        for index in range(1, count + 1)
    )


def align_segment_paths(starts, targets, max_joint_step_deg):
    """按统一归一化进度生成每个双臂屏障的关节目标。"""

    if not isinstance(starts, dict) or not isinstance(targets, dict):
        raise DualPenPickError("分段起点和终点必须按机械臂提供")
    if not starts or set(starts) != set(targets):
        raise DualPenPickError("分段起点与终点机械臂集合必须一致且非空")
    maximum_step = _positive(max_joint_step_deg, "max_joint_step_deg")
    normalized_starts = {
        side: _angles(value, "{}分段起点".format(side))
        for side, value in starts.items()
    }
    normalized_targets = {
        side: _angles(value, "{}分段终点".format(side))
        for side, value in targets.items()
    }
    maximum_delta = max(
        abs(end - begin)
        for side in starts
        for begin, end in zip(normalized_starts[side], normalized_targets[side])
    )
    if maximum_delta <= 1e-9:
        return ()
    count = int(math.ceil(maximum_delta / maximum_step))
    stages = []
    for index in range(1, count + 1):
        fraction = float(index) / count
        stages.append(
            {
                side: [
                    begin + fraction * (end - begin)
                    for begin, end in zip(
                        normalized_starts[side], normalized_targets[side]
                    )
                ]
                for side in starts
            }
        )
    return tuple(stages)


def _no_robot_error(value):
    return value in (0, [0], (0,))


def _read_arm_error(arm, side, sleep_fn=time.sleep):
    last = None
    for attempt in range(5):
        try:
            last = arm.get_error_information()
        except Exception as exc:
            last = exc
        else:
            if last is not None:
                return last
        if attempt < 4:
            sleep_fn(0.05)
    raise DualPenPickError(
        "{}无法读取控制器错误状态：{}".format(side, repr(last))
    )


def _read_arm_angles(arm, side):
    last = None
    for _attempt in range(5):
        last = arm.get_angles()
        try:
            return _angles(last, "{}关节反馈".format(side))
        except DualPenPickError:
            time.sleep(0.05)
    raise DualPenPickError("{}无法读取六关节反馈：{}".format(side, repr(last)))


def _require_arm_safe(arm, side):
    error = _read_arm_error(arm, side)
    if not _no_robot_error(error):
        raise DualPenPickError("{}存在控制器错误：{}".format(side, repr(error)))
    moving = arm.is_moving()
    if moving not in (0, False):
        raise DualPenPickError("{}不是静止状态：{}".format(side, repr(moving)))
    return _read_arm_angles(arm, side)


def _wait_arm_target(
    arm,
    side,
    target,
    tolerance,
    timeout,
    clock_fn,
    sleep_fn,
):
    deadline = clock_fn() + timeout
    last = None
    while True:
        error = _read_arm_error(arm, side, sleep_fn=sleep_fn)
        if not _no_robot_error(error):
            raise DualPenPickError(
                "{}运动期间出现控制器错误：{}".format(side, repr(error))
            )
        last = _read_arm_angles(arm, side)
        moving = arm.is_moving()
        if (
            max(abs(actual - expected) for actual, expected in zip(last, target))
            <= tolerance
            and moving in (0, False)
        ):
            return last
        if clock_fn() >= deadline:
            raise DualPenPickError(
                "{}等待分段目标超时，最后角度={}".format(side, last)
            )
        sleep_fn(0.02)


def stop_all_best_effort(arms):
    """尽力停止所有已经打开的机械臂，不改变夹爪状态。"""

    results = {}
    for side, arm in arms.items():
        try:
            stopper = getattr(arm, "stop", None)
            if not callable(stopper):
                raise DualPenPickError("缺少stop接口")
            value = stopper()
            if value not in (None, 1, True):
                raise DualPenPickError("stop返回{}".format(repr(value)))
            results[side] = {"stopped": True, "error": ""}
        except Exception as exc:
            results[side] = {"stopped": False, "error": str(exc)}
    return results


def execute_motion_stage(
    arms,
    targets_by_arm,
    config,
    clock_fn=time.monotonic,
    sleep_fn=time.sleep,
    speed=None,
):
    """通过逐段线程屏障执行一个单臂或双臂关节阶段。"""

    normalized = validate_config(config)
    selected_speed = normalized["motion"]["speed"] if speed is None else speed
    if type(selected_speed) is not int or not 1 <= selected_speed <= 100:
        raise DualPenPickError("speed必须是1..100的整数")
    started_at = clock_fn()
    if not isinstance(arms, dict) or not arms or set(arms) != set(targets_by_arm):
        raise DualPenPickError("机械臂实例与阶段目标集合不一致")
    starts = {}
    for side, arm in arms.items():
        starts[side] = _require_arm_safe(arm, side)
    stages = align_segment_paths(
        starts,
        targets_by_arm,
        normalized["motion"]["max_joint_step_deg"],
    )
    if not stages:
        return {
            "segment_count": 0,
            "angles_deg": starts,
            "speed": selected_speed,
            "elapsed_s": max(0.0, clock_fn() - started_at),
        }
    timeout = normalized["motion"]["stage_timeout_s"]
    tolerance = normalized["motion"]["joint_arrival_tolerance_deg"]
    last_feedback = dict(starts)
    for stage_index, stage_targets in enumerate(stages, 1):
        start_barrier = threading.Barrier(len(arms))
        results = queue.Queue()

        def worker(side, arm, target):
            try:
                start_barrier.wait(timeout=timeout)
                arm.send_angles(list(target), selected_speed)
                reached = _wait_arm_target(
                    arm,
                    side,
                    target,
                    tolerance,
                    timeout,
                    clock_fn,
                    sleep_fn,
                )
                results.put((side, reached, None))
            except BaseException as exc:
                results.put((side, None, exc))

        threads = [
            threading.Thread(
                target=worker,
                args=(side, arms[side], stage_targets[side]),
                name="dual-pen-motion-{}-{}".format(stage_index, side),
            )
            for side in arms
        ]
        for thread in threads:
            thread.start()
        join_deadline = clock_fn() + timeout + 1.0
        for thread in threads:
            thread.join(max(0.0, join_deadline - clock_fn()))
        stage_results = []
        while not results.empty():
            stage_results.append(results.get_nowait())
        errors = [
            "{}: {}".format(side, error)
            for side, _feedback, error in stage_results
            if error is not None
        ]
        alive = [thread.name for thread in threads if thread.is_alive()]
        if alive:
            errors.append("工作线程未退出：{}".format(",".join(alive)))
        if len(stage_results) != len(arms):
            errors.append("阶段结果数量不足")
        if errors:
            stop_all_best_effort(arms)
            raise DualPenPickError(
                "第{}/{}段失败：{}".format(
                    stage_index, len(stages), "；".join(errors)
                )
            )
        last_feedback = {
            side: feedback for side, feedback, _error in stage_results
        }
        for side, arm in arms.items():
            checked = _require_arm_safe(arm, side)
            if max(
                abs(actual - expected)
                for actual, expected in zip(checked, stage_targets[side])
            ) > tolerance:
                stop_all_best_effort(arms)
                raise DualPenPickError("{}未通过分段后复核".format(side))
            last_feedback[side] = checked
    return {
        "segment_count": len(stages),
        "angles_deg": last_feedback,
        "speed": selected_speed,
        "elapsed_s": max(0.0, clock_fn() - started_at),
    }


def _confirmation_mode(value):
    if value not in ("operator", "automatic"):
        raise DualPenPickError("confirmation_mode必须是operator或automatic")
    return value


def execute_close_stage(
    arms,
    config,
    input_fn=input,
    clock_fn=time.monotonic,
    sleep_fn=time.sleep,
    confirmation_mode="operator",
):
    """同步闭合参与机械臂的夹爪并执行三秒人工确认门。"""

    mode = _confirmation_mode(confirmation_mode)
    normalized = validate_config(config)
    if not isinstance(arms, dict) or not arms:
        raise DualPenPickError("闭合阶段至少需要一条机械臂")
    policy = normalized["gripper"]
    try:
        for side, arm in arms.items():
            mode_setter = getattr(arm, "set_gripper_mode", None)
            value_setter = getattr(arm, "set_gripper_value", None)
            if not callable(mode_setter) or not callable(value_setter):
                raise DualPenPickError("{}缺少夹爪控制接口".format(side))
            mode_setter(policy["mode"])
            enabler = getattr(arm, "set_gripper_enabled", None)
            if callable(enabler):
                enabler(1)
    except Exception as exc:
        stop_all_best_effort(arms)
        raise DualPenPickError("准备夹爪失败：{}".format(exc)) from exc

    barrier = threading.Barrier(len(arms))
    results = queue.Queue()

    def closer(side, arm):
        try:
            barrier.wait(timeout=normalized["motion"]["stage_timeout_s"])
            started = clock_fn()
            arm.set_gripper_value(int(policy["close_value"]), policy["speed"])
            results.put((side, started, None))
        except BaseException as exc:
            results.put((side, None, exc))

    threads = [
        threading.Thread(target=closer, args=(side, arm), name="dual-pen-close-{}".format(side))
        for side, arm in arms.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(normalized["motion"]["stage_timeout_s"] + 1.0)
    close_results = []
    while not results.empty():
        close_results.append(results.get_nowait())
    errors = [
        "{}: {}".format(side, error)
        for side, _started, error in close_results
        if error is not None
    ]
    if len(close_results) != len(arms):
        errors.append("夹爪闭合结果数量不足")
    if any(thread.is_alive() for thread in threads):
        errors.append("夹爪闭合线程未退出")
    if errors:
        stop_all_best_effort(arms)
        raise DualPenPickError("同步闭合失败：{}".format("；".join(errors)))
    starts = [started for _side, started, _error in close_results]
    skew = max(starts) - min(starts) if len(starts) > 1 else 0.0
    if skew > policy["max_parallel_start_skew_s"]:
        stop_all_best_effort(arms)
        raise DualPenPickError(
            "夹爪闭合启动时差{:.6f}秒超过门限".format(skew)
        )
    sleep_fn(policy["hold_s"])
    feedback = {}
    for side, arm in arms.items():
        getter = getattr(arm, "get_gripper_value", None)
        try:
            feedback[side] = getter() if callable(getter) else None
        except Exception:
            feedback[side] = None
    if mode == "operator":
        answer = input_fn("确认所有参与机械臂均已夹稳笔？输入 y：")
        if str(answer).strip().lower() not in ("y", "yes"):
            stop_all_best_effort(arms)
            raise DualPenPickError("操作员未确认夹取稳定；夹爪保持闭合")
    result = {
        "start_skew_s": skew,
        "hold_s": policy["hold_s"],
        "feedback": feedback,
        "confirmation_mode": mode,
    }
    if mode == "operator":
        result["operator_confirmed"] = True
    return result


def _assignment_map(plan):
    assignments = plan.get("assignments") if isinstance(plan, dict) else None
    if not isinstance(assignments, list) or not assignments:
        raise DualPenPickError("计划没有可执行机械臂分配")
    result = {}
    for assignment in assignments:
        side = assignment.get("arm") if isinstance(assignment, dict) else None
        if side not in ("left", "right") or side in result:
            raise DualPenPickError("计划机械臂分配无效或重复")
        result[side] = assignment
    return result


def _waypoint_targets(plan, stage, sides=None):
    assignments = _assignment_map(plan)
    selected = tuple(sides) if sides is not None else tuple(assignments)
    targets = {}
    for side in selected:
        try:
            targets[side] = _angles(
                assignments[side]["candidate"]["plan"]["joint_waypoints"][stage][
                    "angles_deg"
                ],
                "{}.{}目标".format(side, stage),
            )
        except (KeyError, TypeError) as exc:
            raise DualPenPickError("{}计划缺少{}目标".format(side, stage)) from exc
    return targets


def _maximum_joint_error(actual, target):
    actual_values = _angles(actual, "实际关节角")
    target_values = _angles(target, "目标关节角")
    return max(
        abs(value - expected)
        for value, expected in zip(actual_values, target_values)
    )


def execute_prepare_safe_transfer(plan, arms, config, start_angles, now=None):
    """从任务导航起始姿态安全过渡到当前计划的safe_transfer。

    This is deliberately separate from the normal stage records: it establishes
    the physical precondition required by the first ``hover`` command.  The
    hover lifecycle gate still re-reads the arm feedback after this function
    returns, so a stale or partial prepare cannot be accepted.
    """

    normalized = validate_config(config)
    assignments = _assignment_map(plan)
    if not isinstance(arms, dict) or set(arms) != set(assignments):
        raise DualPenPickError("prepare要求机械臂实例与计划分配完全一致")
    if not isinstance(start_angles, dict):
        raise DualPenPickError("prepare起始姿态必须按机械臂提供")
    captured_text = plan.get("scan_captured_utc")
    maximum_age = plan.get("scan_max_age_s")
    if captured_text is not None or maximum_age is not None:
        reference = now or datetime.now(timezone.utc)
        if not isinstance(reference, datetime) or reference.tzinfo is None:
            raise DualPenPickError("prepare的now必须是包含时区的datetime")
        captured = _parse_utc(captured_text, "scan_captured_utc")
        age = (
            reference.astimezone(timezone.utc) - captured
        ).total_seconds()
        if age < -1.0:
            raise DualPenPickError("prepare计划扫描时间位于未来")
        if age > _positive(maximum_age, "scan_max_age_s"):
            raise DualPenPickError(
                "prepare计划扫描已过期：{:.1f}秒，允许{:.1f}秒".format(
                    age, float(maximum_age)
                )
            )

    selected_start = {}
    for side in assignments:
        if side not in start_angles:
            raise DualPenPickError("start_angles_deg缺少{}臂".format(side))
        selected_start[side] = _angles(
            start_angles[side], "start_angles_deg.{}".format(side)
        )
    safe_targets = _waypoint_targets(plan, "safe_transfer")
    current = {
        side: _require_arm_safe(arm, side)
        for side, arm in arms.items()
    }
    start_tolerance = normalized["motion"]["start_tolerance_deg"]
    current_is_start = all(
        _maximum_joint_error(current[side], selected_start[side])
        <= start_tolerance
        for side in assignments
    )
    current_is_safe = all(
        _maximum_joint_error(current[side], safe_targets[side])
        <= start_tolerance
        for side in assignments
    )
    if current_is_safe:
        return {
            "command": "prepare",
            "result": "passed",
            "from_stage": "safe_transfer",
            "final_stage": "safe_transfer",
            "motion": {
                "segment_count": 0,
                "angles_deg": current,
                "speed": motion_speed(normalized, "transit"),
                "elapsed_s": 0.0,
            },
        }
    if not current_is_start:
        details = []
        for side in assignments:
            details.append(
                "{}臂偏离start={:.2f}度,safe_transfer={:.2f}度".format(
                    side,
                    _maximum_joint_error(current[side], selected_start[side]),
                    _maximum_joint_error(current[side], safe_targets[side]),
                )
            )
        raise DualPenPickError(
            "prepare拒绝未知起始姿态：{}；请先回到全任务start_angles_deg".format(
                "；".join(details)
            )
        )

    motion = execute_motion_stage(
        arms,
        safe_targets,
        normalized,
        speed=motion_speed(normalized, "transit"),
    )
    final_feedback = {
        side: _require_arm_safe(arm, side)
        for side, arm in arms.items()
    }
    arrival_tolerance = normalized["motion"]["joint_arrival_tolerance_deg"]
    for side in assignments:
        maximum_error = _maximum_joint_error(
            final_feedback[side], safe_targets[side]
        )
        if maximum_error > arrival_tolerance:
            raise DualPenPickError(
                "{}臂prepare到达safe_transfer后复核失败：最大误差{:.2f}度".format(
                    side, maximum_error
                )
            )
    motion["angles_deg"] = final_feedback
    return {
        "command": "prepare",
        "result": "passed",
        "from_stage": "start",
        "final_stage": "safe_transfer",
        "motion": motion,
    }


def _set_gripper_open(arms, config):
    policy = validate_config(config)["gripper"]
    for side, arm in arms.items():
        mode_setter = getattr(arm, "set_gripper_mode", None)
        value_setter = getattr(arm, "set_gripper_value", None)
        if not callable(mode_setter) or not callable(value_setter):
            raise DualPenPickError("{}缺少夹爪控制接口".format(side))
        mode_setter(policy["mode"])
        enabler = getattr(arm, "set_gripper_enabled", None)
        if callable(enabler):
            enabler(1)
        value_setter(int(policy["open_value"]), policy["speed"])


def _open_grippers_parallel(arms, config):
    policy = validate_config(config)["gripper"]
    barrier = threading.Barrier(len(arms))
    results = queue.Queue()

    def opener(side, arm):
        try:
            barrier.wait(timeout=validate_config(config)["motion"]["stage_timeout_s"])
            arm.set_gripper_value(int(policy["open_value"]), policy["speed"])
            results.put((side, None))
        except BaseException as exc:
            results.put((side, exc))

    for side, arm in arms.items():
        mode_setter = getattr(arm, "set_gripper_mode", None)
        value_setter = getattr(arm, "set_gripper_value", None)
        if not callable(mode_setter) or not callable(value_setter):
            raise DualPenPickError("{}缺少夹爪控制接口".format(side))
        mode_setter(policy["mode"])
        enabler = getattr(arm, "set_gripper_enabled", None)
        if callable(enabler):
            enabler(1)
    threads = [
        threading.Thread(target=opener, args=(side, arm))
        for side, arm in arms.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(validate_config(config)["motion"]["stage_timeout_s"] + 1.0)
    values = []
    while not results.empty():
        values.append(results.get_nowait())
    errors = ["{}: {}".format(side, error) for side, error in values if error]
    if len(values) != len(arms) or any(thread.is_alive() for thread in threads):
        errors.append("夹爪打开线程未完整退出")
    if errors:
        stop_all_best_effort(arms)
        raise DualPenPickError("同步打开夹爪失败：{}".format("；".join(errors)))


def execute_hover(plan, arms, config):
    """按计划模式进入首个现场确认悬停状态。"""

    mode = plan.get("mode")
    if mode == "relocation_required":
        raise DualPenPickError("同侧双笔计划禁止执行hover")
    _set_gripper_open(arms, config)
    transit_speed = motion_speed(config, "transit")
    if mode in ("parallel", "single"):
        motion = execute_motion_stage(
            arms,
            _waypoint_targets(plan, "hover"),
            config,
            speed=transit_speed,
        )
        final_stages = {side: "hover" for side in arms}
        final_stage = "hover"
    elif mode == "sequential":
        if "left" not in arms:
            raise DualPenPickError("分时模式缺少左臂")
        motion = execute_motion_stage(
            {"left": arms["left"]},
            _waypoint_targets(plan, "hover", ("left",)),
            config,
            speed=transit_speed,
        )
        final_stages = {
            side: ("hover" if side == "left" else "safe_transfer")
            for side in arms
        }
        final_stage = "sequential_ready"
    else:
        raise DualPenPickError("未知计划模式：{}".format(mode))
    return {
        "command": "hover",
        "result": "passed",
        "final_stage": final_stage,
        "final_stages": final_stages,
        "motion": motion,
    }


def execute_grasp(
    plan,
    arms,
    config,
    stop_before_close=False,
    input_fn=input,
    confirmation_mode="operator",
    sleep_fn=time.sleep,
):
    """执行停在闭合前的空载检查或正式夹取与抬升。"""

    confirmation = _confirmation_mode(confirmation_mode)
    transit_speed = motion_speed(config, "transit")
    approach_speed = motion_speed(config, "approach")
    lift_speed = motion_speed(config, "lift")

    def close_stage(selected_arms):
        if confirmation == "operator" and sleep_fn is time.sleep:
            return execute_close_stage(
                selected_arms, config, input_fn=input_fn
            )
        return execute_close_stage(
            selected_arms,
            config,
            input_fn=input_fn,
            sleep_fn=sleep_fn,
            confirmation_mode=confirmation,
        )

    mode = plan.get("mode")
    if mode in ("parallel", "single"):
        hover = execute_motion_stage(
            arms,
            _waypoint_targets(plan, "hover"),
            config,
            speed=transit_speed,
        )
        approach = execute_motion_stage(
            arms,
            _waypoint_targets(plan, "grasp"),
            config,
            speed=approach_speed,
        )
        if stop_before_close:
            return {
                "command": "approach_check",
                "result": "passed",
                "final_stage": "grasp",
                "final_stages": {side: "grasp" for side in arms},
                "hover": hover,
                "approach": approach,
            }
        close = close_stage(arms)
        lift = execute_motion_stage(
            arms,
            _waypoint_targets(plan, "lift"),
            config,
            speed=lift_speed,
        )
        return {
            "command": "grasp",
            "result": "passed",
            "final_stage": "lift",
            "final_stages": {side: "lift" for side in arms},
            "hover": hover,
            "approach": approach,
            "close": close,
            "lift": lift,
        }
    if mode != "sequential":
        raise DualPenPickError("该模式不能执行grasp")
    if set(arms) != {"left", "right"}:
        raise DualPenPickError("分时抓取要求左右臂均已连接")
    if stop_before_close:
        checks = {}
        # 左臂从hover下降并复核，然后退回安全点；右臂随后单独复核。
        checks["left_hover"] = execute_motion_stage(
            {"left": arms["left"]},
            _waypoint_targets(plan, "hover", ("left",)),
            config,
            speed=transit_speed,
        )
        checks["left_approach"] = execute_motion_stage(
            {"left": arms["left"]},
            _waypoint_targets(plan, "grasp", ("left",)),
            config,
            speed=approach_speed,
        )
        execute_motion_stage(
            {"left": arms["left"]},
            _waypoint_targets(plan, "hover", ("left",)),
            config,
            speed=transit_speed,
        )
        execute_motion_stage(
            {"left": arms["left"]},
            _waypoint_targets(plan, "safe_transfer", ("left",)),
            config,
            speed=transit_speed,
        )
        checks["right_hover"] = execute_motion_stage(
            {"right": arms["right"]},
            _waypoint_targets(plan, "hover", ("right",)),
            config,
            speed=transit_speed,
        )
        checks["right_approach"] = execute_motion_stage(
            {"right": arms["right"]},
            _waypoint_targets(plan, "grasp", ("right",)),
            config,
            speed=approach_speed,
        )
        execute_motion_stage(
            {"right": arms["right"]},
            _waypoint_targets(plan, "hover", ("right",)),
            config,
            speed=transit_speed,
        )
        execute_motion_stage(
            {"right": arms["right"]},
            _waypoint_targets(plan, "safe_transfer", ("right",)),
            config,
            speed=transit_speed,
        )
        return {
            "command": "approach_check",
            "result": "passed",
            "final_stage": "safe_transfer",
            "final_stages": {"left": "safe_transfer", "right": "safe_transfer"},
            "checks": checks,
        }
    results = {}
    results["left_hover"] = execute_motion_stage(
        {"left": arms["left"]},
        _waypoint_targets(plan, "hover", ("left",)),
        config,
        speed=transit_speed,
    )
    results["left_approach"] = execute_motion_stage(
        {"left": arms["left"]},
        _waypoint_targets(plan, "grasp", ("left",)),
        config,
        speed=approach_speed,
    )
    results["left_close"] = close_stage({"left": arms["left"]})
    results["left_lift"] = execute_motion_stage(
        {"left": arms["left"]},
        _waypoint_targets(plan, "lift", ("left",)),
        config,
        speed=lift_speed,
    )
    results["right_hover"] = execute_motion_stage(
        {"right": arms["right"]},
        _waypoint_targets(plan, "hover", ("right",)),
        config,
        speed=transit_speed,
    )
    results["right_approach"] = execute_motion_stage(
        {"right": arms["right"]},
        _waypoint_targets(plan, "grasp", ("right",)),
        config,
        speed=approach_speed,
    )
    results["right_close"] = close_stage({"right": arms["right"]})
    results["right_lift"] = execute_motion_stage(
        {"right": arms["right"]},
        _waypoint_targets(plan, "lift", ("right",)),
        config,
        speed=lift_speed,
    )
    return {
        "command": "grasp",
        "result": "passed",
        "final_stage": "lift",
        "final_stages": {"left": "lift", "right": "lift"},
        "sequential": results,
    }


def execute_release(plan, arms, config, input_fn=input):
    """下降到浅释放点，确认后开爪并撤回。"""

    mode = plan.get("mode")
    if mode in ("parallel", "single"):
        descent = execute_motion_stage(
            arms, _waypoint_targets(plan, "release"), config
        )
        if str(input_fn("确认所有笔已接近桌面且可安全释放？输入 y：")).strip().lower() not in ("y", "yes"):
            stop_all_best_effort(arms)
            raise DualPenPickError("操作员取消释放；夹爪保持闭合")
        _open_grippers_parallel(arms, config)
        retreat = execute_motion_stage(
            arms, _waypoint_targets(plan, "hover"), config
        )
        return {
            "command": "release",
            "result": "passed",
            "final_stage": "hover",
            "final_stages": {side: "hover" for side in arms},
            "descent": descent,
            "retreat": retreat,
        }
    if mode != "sequential":
        raise DualPenPickError("该模式不能执行release")
    results = {}
    for side in ("left", "right"):
        results[side + "_descent"] = execute_motion_stage(
            {side: arms[side]},
            _waypoint_targets(plan, "release", (side,)),
            config,
        )
        if str(input_fn("确认{}臂笔已接近桌面且可安全释放？输入 y：".format(side))).strip().lower() not in ("y", "yes"):
            stop_all_best_effort(arms)
            raise DualPenPickError("操作员取消{}臂释放".format(side))
        _set_gripper_open({side: arms[side]}, config)
        results[side + "_hover"] = execute_motion_stage(
            {side: arms[side]},
            _waypoint_targets(plan, "hover", (side,)),
            config,
        )
        results[side + "_safe"] = execute_motion_stage(
            {side: arms[side]},
            _waypoint_targets(plan, "safe_transfer", (side,)),
            config,
        )
    return {
        "command": "release",
        "result": "passed",
        "final_stage": "safe_transfer",
        "final_stages": {"left": "safe_transfer", "right": "safe_transfer"},
        "sequential": results,
    }


def execute_retreat(plan, arms, config, start_stages):
    """仅在空载状态按已验证路点逆向撤回安全转移点。"""

    if not isinstance(start_stages, dict) or set(start_stages) != set(arms):
        raise DualPenPickError("retreat起始阶段必须覆盖所有参与机械臂")
    if any(
        stage not in ("safe_transfer", "hover", "grasp")
        for stage in start_stages.values()
    ):
        raise DualPenPickError("retreat起始阶段不是已知空载姿态")
    _set_gripper_open(arms, config)
    steps = {}
    grasp_sides = tuple(
        side for side in arms if start_stages[side] == "grasp"
    )
    if grasp_sides:
        steps["grasp_to_hover"] = execute_motion_stage(
            {side: arms[side] for side in grasp_sides},
            _waypoint_targets(plan, "hover", grasp_sides),
            config,
        )
    active_sides = tuple(
        side for side in arms if start_stages[side] != "safe_transfer"
    )
    if active_sides:
        steps["hover_to_safe_transfer"] = execute_motion_stage(
            {side: arms[side] for side in active_sides},
            _waypoint_targets(plan, "safe_transfer", active_sides),
            config,
        )
    return {
        "command": "retreat",
        "result": "passed",
        "final_stage": "safe_transfer",
        "final_stages": {side: "safe_transfer" for side in arms},
        "steps": steps,
    }


def preflight_arms(plan, config, arm_factory):
    """只创建计划分配的机械臂并验证上电、静止和无错误。"""

    if not callable(arm_factory):
        raise DualPenPickError("arm_factory必须可调用")
    normalized = validate_config(config)
    assignments = _assignment_map(plan)
    opened = {}
    try:
        for side in assignments:
            device = normalized["arms"][side]["device"]
            arm = arm_factory(side, device)
            opened[side] = arm
            if arm.is_power_on() not in (1, True):
                raise DualPenPickError("{}臂未上电".format(side))
            _require_arm_safe(arm, side)
        return opened
    except Exception:
        stop_all_best_effort(opened)
        for arm in opened.values():
            _close_arm(arm)
        raise


def _close_arm(arm):
    reader = getattr(arm, "read_threading", None)
    if reader is not None and callable(getattr(reader, "is_alive", None)) and reader.is_alive():
        return
    closer = getattr(arm, "close", None)
    if callable(closer):
        closer()


def ensure_device_ready(device):
    if not os.path.exists(device):
        raise DualPenPickError("设备不存在：{}".format(device))
    if not stat.S_ISCHR(os.stat(device).st_mode):
        raise DualPenPickError("目标不是字符设备：{}".format(device))
    if not os.access(device, os.R_OK | os.W_OK):
        raise DualPenPickError("当前用户没有设备读写权限：{}".format(device))
    try:
        result = subprocess.run(
            ("fuser", device),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    except (FileNotFoundError, OSError):
        result = None
    if result is not None and result.returncode == 0 and result.stdout.split():
        raise DualPenPickError(
            "设备已被其他进程占用：{}".format(" ".join(result.stdout.split()))
        )
    return os.path.realpath(device)


def _read_json_file(path, label):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DualPenPickError("无法读取{}：{}".format(label, path)) from exc
    if not isinstance(value, dict):
        raise DualPenPickError("{}顶层必须是字典".format(label))
    return value


def _load_dynamic_module():
    source = Path(__file__).with_name("dynamic_pen_pick.py")
    specification = importlib.util.spec_from_file_location(
        "robotac_arm_dynamic_for_dual_pen", source
    )
    if specification is None or specification.loader is None:
        raise DualPenPickError("无法加载dynamic_pen_pick规划器")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _production_planner(now=None):
    dynamic = _load_dynamic_module()
    cache = {}

    def planner(side, snapshot, arm_config):
        if side not in cache:
            grid = dynamic.load_grid(arm_config["grid"], require_complete=True)
            handeye = dynamic._read_yaml(arm_config["handeye"])
            cache[side] = (grid, handeye)
        grid, handeye = cache[side]
        plan = dynamic.build_dynamic_plan(snapshot, handeye, grid, now=now)
        result = copy.deepcopy(plan)
        result["joint_limits_deg"] = copy.deepcopy(grid["joint_limits_deg"])
        return result

    return planner


def load_stage_records(plan_path):
    source = Path(plan_path)
    try:
        plan = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DualPenPickError("无法读取阶段计划") from exc
    plan_id = _validate_plan_id(plan)
    directory = source.parent.parent / "runs" / plan_id
    records = []
    if directory.exists():
        for path in directory.glob("*.json"):
            record = _read_json_file(path, "阶段记录")
            recorded = record.get("recorded_utc")
            if isinstance(recorded, str):
                order = _parse_utc(recorded, "recorded_utc").timestamp()
            else:
                order = path.stat().st_mtime
            records.append((order, path.name, record))
    records.sort(key=lambda item: (item[0], item[1]))
    return [record for _order, _name, record in records]


def build_parser():
    parser = argparse.ArgumentParser(description="ROBOTAC动态双笔协同夹取")
    parser.add_argument("--config", type=Path, required=True, help="双笔协调配置YAML")
    parser.add_argument("--scan", type=Path, help="pen_yolo.py多笔扫描JSON")
    parser.add_argument("--plan", type=Path, help="plan命令生成的不可变计划JSON")
    parser.add_argument(
        "--start-config",
        type=Path,
        help="包含全任务start_angles_deg的配置YAML；prepare时默认使用双笔配置同目录的robotac_full_task.yaml",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="纯离线生成多笔分配和关节计划")
    prepare = commands.add_parser(
        "prepare", help="从全任务起始姿态安全过渡到本计划safe_transfer"
    )
    prepare.add_argument("--execute", action="store_true")
    for name in ("hover", "release", "retreat"):
        action = commands.add_parser(name)
        action.add_argument("--execute", action="store_true")
    grasp = commands.add_parser("grasp")
    grasp.add_argument("--execute", action="store_true")
    grasp.add_argument("--stop-before-close", action="store_true")
    return parser


def _print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main(
    argv=None,
    input_fn=input,
    arm_factory=None,
    device_checker=ensure_device_ready,
    planner_fn=None,
    now=None,
):
    args = build_parser().parse_args(argv)
    arms = {}
    try:
        config = load_config(args.config)
        if args.command == "plan":
            if args.start_config is not None:
                raise DualPenPickError("plan不能提供--start-config")
            if args.scan is None or args.plan is not None:
                raise DualPenPickError("plan必须提供--scan且不能提供--plan")
            scan = _read_json_file(args.scan, "扫描JSON")
            plan = build_coordinated_plan(
                scan,
                config,
                planner_fn or _production_planner(now=now),
                now=now,
            )
            plan_path = write_plan_atomic(
                plan, Path(config["records"]["directory"]) / "plans"
            )
            output = copy.deepcopy(plan)
            output["plan_file"] = str(plan_path)
            _print_json(output)
            return 0

        if not getattr(args, "execute", False):
            print("[FAIL] 未提供--execute，没有连接或移动机械臂")
            return 2
        if args.plan is None or args.scan is not None:
            raise DualPenPickError("真机阶段必须提供--plan且不能提供--scan")
        plan = load_plan(args.plan, config)
        if plan.get("mode") == "relocation_required":
            raise DualPenPickError("该计划需要第二阶段跨区转移")
        if args.command != "prepare" and args.start_config is not None:
            raise DualPenPickError("--start-config只允许prepare命令使用")
        start_angles = None
        if args.command == "prepare":
            start_config = args.start_config
            if start_config is None:
                start_config = Path(args.config).resolve().with_name(
                    "robotac_full_task.yaml"
                )
            start_angles = load_start_angles(start_config)
        if input_fn is input and not sys.stdin.isatty():
            raise DualPenPickError("真机运动需要交互式终端确认")
        if str(input_fn("确认双臂路径无遮挡并有人看守急停？输入 y：")).strip().lower() not in ("y", "yes"):
            raise DualPenPickError("操作员取消，未连接机械臂")

        assignments = _assignment_map(plan)
        for side in assignments:
            device_checker(config["arms"][side]["device"])
        if arm_factory is None:
            from pymycobot import Mercury
            factory = lambda _side, device: Mercury(device)
        else:
            factory = lambda side, device: arm_factory(device)
        arms = preflight_arms(plan, config, factory)
        if args.command == "prepare":
            result = execute_prepare_safe_transfer(
                plan,
                arms,
                config,
                start_angles,
                now=now,
            )
            _print_json(result)
            return 0

        actual = {side: _require_arm_safe(arm, side) for side, arm in arms.items()}
        records = load_stage_records(args.plan)
        expected_stages = validate_stage_transition(
            plan, records, args.command, actual, now=now
        )
        if args.command == "hover":
            result = execute_hover(plan, arms, config)
        elif args.command == "grasp":
            result = execute_grasp(
                plan,
                arms,
                config,
                stop_before_close=args.stop_before_close,
                input_fn=input_fn,
            )
        elif args.command == "release":
            result = execute_release(plan, arms, config, input_fn=input_fn)
        else:
            result = execute_retreat(plan, arms, config, expected_stages)
        record = copy.deepcopy(result)
        record["plan_id"] = plan["plan_id"]
        record["recorded_utc"] = datetime.now(timezone.utc).isoformat()
        record_path = append_stage_record(args.plan, record)
        result["record_file"] = str(record_path)
        _print_json(result)
        return 0
    except DualPenPickError as exc:
        print("[FAIL] {}".format(exc))
        if arms:
            stop_all_best_effort(arms)
        return 1
    except KeyboardInterrupt:
        print("\n[WARN] 操作员中断，正在停止所有已连接机械臂")
        if arms:
            stop_all_best_effort(arms)
        return 130
    except Exception as exc:
        print("[FAIL] 双笔协调器异常：{}".format(exc))
        if arms:
            stop_all_best_effort(arms)
        return 1
    finally:
        for arm in arms.values():
            _close_arm(arm)


if __name__ == "__main__":
    sys.exit(main())
