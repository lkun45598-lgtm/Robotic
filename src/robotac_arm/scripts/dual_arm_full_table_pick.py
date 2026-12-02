#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ROBOTAC双臂全桌面抓取调度的纯配置边界。

本文件的配置与几何校验不依赖ROS、pymycobot或Ultralytics，便于在Windows
电脑端直接测试。真机执行入口将在后续任务中增加，并且只能接受ready配置。
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import numbers
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath


_TOP_LEVEL_FIELDS = {
    "schema_version",
    "status",
    "common_frame",
    "table_plane_axes",
    "table_polygon_common_m",
    "split_axis",
    "split_value_m",
    "left_side_relation",
    "overlap_width_m",
    "overlap_polygon_common_m",
    "arms",
    "routing",
}
_ARM_FIELDS = {"grid", "handeye", "record_dir"}
_ROUTING_FIELDS = {"outside_policy", "overlap_policy", "tie_break_arm"}
_EPSILON = 1e-12


class FullTablePickError(RuntimeError):
    """调度配置、视觉目标或执行状态不满足要求。"""


def _yaml_module():
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - 仅机器人缺依赖时触发
        raise FullTablePickError("缺少PyYAML，无法读取全桌调度配置") from exc
    return yaml


def _required(mapping, name):
    if name not in mapping:
        raise FullTablePickError("全桌调度配置缺少{}".format(name))
    return mapping[name]


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise FullTablePickError("{}必须是有限数值".format(name))
    result = float(value)
    if not math.isfinite(result):
        raise FullTablePickError("{}必须是有限数值".format(name))
    return result


def _point(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise FullTablePickError("{}必须包含两个有限数值".format(name))
    return [
        _number(value[0], "{}[0]".format(name)),
        _number(value[1], "{}[1]".format(name)),
    ]


def _vector3(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise FullTablePickError("{}必须包含三个有限数值".format(name))
    return [
        _number(item, "{}[{}]".format(name, index))
        for index, item in enumerate(value)
    ]


def _scan_captured_utc(scan, now):
    if now is not None and (
        not isinstance(now, datetime) or now.tzinfo is None
    ):
        raise FullTablePickError("now必须是包含时区的datetime")
    field = "captured_utc" if "captured_utc" in scan else "created_at"
    value = scan.get(field)
    if not isinstance(value, str) or not value:
        raise FullTablePickError("扫描结果缺少有效时间字段")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        captured = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise FullTablePickError("扫描结果{}格式无效".format(field)) from exc
    if captured.tzinfo is None:
        if field == "captured_utc":
            raise FullTablePickError("captured_utc必须包含时区")
        reference = now or datetime.now().astimezone()
        captured = captured.replace(tzinfo=reference.tzinfo)
    return captured.astimezone(timezone.utc).isoformat()


def scan_pen_to_snapshot(scan, now=None):
    """把公共坐标扫描结果适配成现有九点规划器可消费的单笔快照。"""
    if not isinstance(scan, dict):
        raise FullTablePickError("扫描结果必须是JSON字典")
    if type(scan.get("version")) is not int or scan.get("version") != 1:
        raise FullTablePickError("扫描结果version必须为1")
    if scan.get("coordinate_frame") != "screen_left_center_optical":
        raise FullTablePickError(
            "coordinate_frame必须为screen_left_center_optical"
        )
    pens = scan.get("pens")
    pen_count = scan.get("pen_count")
    if type(pen_count) is not int or not isinstance(pens, list):
        raise FullTablePickError("扫描结果pen_count必须与pens列表一致")
    if pen_count != len(pens):
        raise FullTablePickError("扫描结果pen_count与pens长度矛盾")
    if pen_count != 1:
        raise FullTablePickError("全桌抓取必须恰好识别到一支笔")
    if not isinstance(pens[0], dict):
        raise FullTablePickError("扫描结果单笔记录必须是字典")

    result = copy.deepcopy(scan)
    pen = result["pens"][0]
    pen["center_common_m"] = _vector3(
        pen.get("center_common_m"), "center_common_m"
    )
    if "grasp_center_common_m" in pen:
        grasp_center = _vector3(
            pen["grasp_center_common_m"], "grasp_center_common_m"
        )
    else:
        grasp_center = list(pen["center_common_m"])
    pen["grasp_center_common_m"] = grasp_center
    pen["axis_common_unit"] = _vector3(
        pen.get("axis_common_unit"), "axis_common_unit"
    )

    result["version"] = 1
    result["view"] = "center"
    result["coordinate_frame"] = "screen_left_center_optical"
    result["captured_utc"] = _scan_captured_utc(scan, now)
    result["pen_count"] = 1
    return result


def _orientation(first, second, third):
    return (
        (second[0] - first[0]) * (third[1] - first[1])
        - (second[1] - first[1]) * (third[0] - first[0])
    )


def _on_segment(point, start, end):
    if abs(_orientation(start, end, point)) > _EPSILON:
        return False
    return (
        min(start[0], end[0]) - _EPSILON
        <= point[0]
        <= max(start[0], end[0]) + _EPSILON
        and min(start[1], end[1]) - _EPSILON
        <= point[1]
        <= max(start[1], end[1]) + _EPSILON
    )


def _segments_intersect(first_start, first_end, second_start, second_end):
    orientations = (
        _orientation(first_start, first_end, second_start),
        _orientation(first_start, first_end, second_end),
        _orientation(second_start, second_end, first_start),
        _orientation(second_start, second_end, first_end),
    )
    if (
        (orientations[0] > _EPSILON and orientations[1] < -_EPSILON)
        or (orientations[0] < -_EPSILON and orientations[1] > _EPSILON)
    ) and (
        (orientations[2] > _EPSILON and orientations[3] < -_EPSILON)
        or (orientations[2] < -_EPSILON and orientations[3] > _EPSILON)
    ):
        return True
    return (
        (abs(orientations[0]) <= _EPSILON and _on_segment(second_start, first_start, first_end))
        or (abs(orientations[1]) <= _EPSILON and _on_segment(second_end, first_start, first_end))
        or (abs(orientations[2]) <= _EPSILON and _on_segment(first_start, second_start, second_end))
        or (abs(orientations[3]) <= _EPSILON and _on_segment(first_end, second_start, second_end))
    )


def _polygon(value, name, allow_empty=False):
    if not isinstance(value, list):
        raise FullTablePickError("{}必须是点列表".format(name))
    if not value and allow_empty:
        return []
    if len(value) < 3:
        raise FullTablePickError("{}必须至少包含三个点".format(name))
    points = [
        _point(item, "{}[{}]".format(name, index))
        for index, item in enumerate(value)
    ]
    if len({tuple(point) for point in points}) != len(points):
        raise FullTablePickError("{}不能包含重复点".format(name))
    doubled_area = sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )
    if abs(doubled_area) <= _EPSILON:
        raise FullTablePickError("{}不能退化为直线或零面积".format(name))
    for first_index in range(len(points)):
        first_end = (first_index + 1) % len(points)
        for second_index in range(first_index + 1, len(points)):
            second_end = (second_index + 1) % len(points)
            if (
                first_index == second_index
                or first_end == second_index
                or second_end == first_index
            ):
                continue
            if _segments_intersect(
                points[first_index],
                points[first_end],
                points[second_index],
                points[second_end],
            ):
                raise FullTablePickError("{}边界不能自相交".format(name))
    return points


def _point_in_polygon(point, polygon):
    inside = False
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        if _on_segment(point, start, end):
            return True
        if (start[1] > point[1]) != (end[1] > point[1]):
            crossing_x = (
                start[0]
                + (point[1] - start[1])
                * (end[0] - start[0])
                / (end[1] - start[1])
            )
            if point[0] < crossing_x:
                inside = not inside
    return inside


def _validate_overlap_inside_table(overlap, table):
    for index, point in enumerate(overlap):
        if not _point_in_polygon(point, table):
            raise FullTablePickError(
                "overlap_polygon_common_m[{}]必须位于table_polygon_common_m内".format(
                    index
                )
            )
    for index, start in enumerate(overlap):
        end = overlap[(index + 1) % len(overlap)]
        parameters = [0.0, 1.0]
        for table_index, table_start in enumerate(table):
            table_end = table[(table_index + 1) % len(table)]
            parameters.extend(
                _segment_intersection_parameters(
                    start, end, table_start, table_end
                )
            )
        ordered = []
        for parameter in sorted(parameters):
            if not ordered or abs(parameter - ordered[-1]) > _EPSILON:
                ordered.append(parameter)
        for first, second in zip(ordered, ordered[1:]):
            if second - first <= _EPSILON:
                continue
            parameter = (first + second) / 2.0
            point = [
                start[0] + parameter * (end[0] - start[0]),
                start[1] + parameter * (end[1] - start[1]),
            ]
            if not _point_in_polygon(point, table):
                raise FullTablePickError(
                    "overlap_polygon_common_m边界必须完全位于"
                    "table_polygon_common_m内"
                )


def _cross(first, second):
    return first[0] * second[1] - first[1] * second[0]


def _segment_intersection_parameters(start, end, boundary_start, boundary_end):
    """返回目标线段与一条边界边相交位置的精确参数。"""
    direction = [end[0] - start[0], end[1] - start[1]]
    boundary_direction = [
        boundary_end[0] - boundary_start[0],
        boundary_end[1] - boundary_start[1],
    ]
    offset = [boundary_start[0] - start[0], boundary_start[1] - start[1]]
    denominator = _cross(direction, boundary_direction)
    if abs(denominator) > _EPSILON:
        parameter = _cross(offset, boundary_direction) / denominator
        boundary_parameter = _cross(offset, direction) / denominator
        if (
            -_EPSILON <= parameter <= 1.0 + _EPSILON
            and -_EPSILON <= boundary_parameter <= 1.0 + _EPSILON
        ):
            return [min(1.0, max(0.0, parameter))]
        return []
    if abs(_cross(offset, direction)) > _EPSILON:
        return []
    squared_length = direction[0] ** 2 + direction[1] ** 2
    if squared_length <= _EPSILON:
        return [0.0]
    first_parameter = (
        offset[0] * direction[0] + offset[1] * direction[1]
    ) / squared_length
    far_offset = [boundary_end[0] - start[0], boundary_end[1] - start[1]]
    second_parameter = (
        far_offset[0] * direction[0] + far_offset[1] * direction[1]
    ) / squared_length
    overlap_start = max(0.0, min(first_parameter, second_parameter))
    overlap_end = min(1.0, max(first_parameter, second_parameter))
    if overlap_start > overlap_end + _EPSILON:
        return []
    return [overlap_start, overlap_end]


def _absolute_path(value, name):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise FullTablePickError("{}必须是非空绝对路径".format(name))
    normalized = value.strip()
    if not (
        PurePosixPath(normalized).is_absolute()
        or PureWindowsPath(normalized).is_absolute()
    ):
        raise FullTablePickError("{}必须是绝对路径".format(name))
    return normalized


def load_dispatch_config(path):
    """读取YAML并返回经过严格校验的全桌调度配置。"""
    source = Path(path)
    yaml_module = _yaml_module()
    try:
        with source.open("r", encoding="utf-8") as handle:
            data = yaml_module.safe_load(handle)
    except OSError as exc:
        raise FullTablePickError("无法读取全桌调度配置：{}".format(source)) from exc
    except yaml_module.YAMLError as exc:
        raise FullTablePickError("全桌调度配置YAML无效：{}".format(source)) from exc
    return validate_dispatch_config(data)


def validate_dispatch_config(data):
    """规范化调度配置；返回深拷贝，绝不修改调用方数据或补几何默认值。"""
    if not isinstance(data, dict):
        raise FullTablePickError("全桌调度配置必须是YAML字典")
    result = copy.deepcopy(data)
    missing = _TOP_LEVEL_FIELDS - set(result)
    if missing:
        raise FullTablePickError(
            "全桌调度配置缺少{}".format(sorted(missing)[0])
        )
    unknown = set(result) - _TOP_LEVEL_FIELDS
    if unknown:
        unknown_name = repr(next(iter(unknown)))
        raise FullTablePickError(
            "全桌调度配置包含未知字段{}".format(unknown_name)
        )

    if type(result["schema_version"]) is not int or result["schema_version"] != 1:
        raise FullTablePickError("schema_version必须为1")
    if result["status"] not in ("collecting", "ready"):
        raise FullTablePickError("status必须为collecting或ready")
    ready = result["status"] == "ready"
    if result["common_frame"] != "screen_left_center_optical":
        raise FullTablePickError(
            "common_frame必须为screen_left_center_optical"
        )
    if result["table_plane_axes"] != ["x", "z"]:
        raise FullTablePickError("table_plane_axes必须为[x, z]")

    result["table_polygon_common_m"] = _polygon(
        result["table_polygon_common_m"],
        "table_polygon_common_m",
        allow_empty=not ready,
    )
    if result["split_axis"] != "x":
        raise FullTablePickError("split_axis必须为x")
    if result["split_value_m"] is None and not ready:
        pass
    else:
        result["split_value_m"] = _number(
            result["split_value_m"], "split_value_m"
        )
    relation = result["left_side_relation"]
    if relation is None and not ready:
        pass
    elif relation not in ("smaller_x", "larger_x"):
        raise FullTablePickError(
            "left_side_relation必须为smaller_x或larger_x"
        )
    result["overlap_width_m"] = _number(
        result["overlap_width_m"], "overlap_width_m"
    )
    if result["overlap_width_m"] <= 0.0:
        raise FullTablePickError("overlap_width_m必须大于0")
    result["overlap_polygon_common_m"] = _polygon(
        result["overlap_polygon_common_m"],
        "overlap_polygon_common_m",
        allow_empty=not ready,
    )

    table = result["table_polygon_common_m"]
    overlap = result["overlap_polygon_common_m"]
    if table and overlap:
        _validate_overlap_inside_table(overlap, table)
    if table and result["split_value_m"] is not None:
        split_index = result["table_plane_axes"].index(result["split_axis"])
        table_values = [point[split_index] for point in table]
        if not min(table_values) <= result["split_value_m"] <= max(table_values):
            raise FullTablePickError("split_value_m必须位于桌面多边形范围内")

    arms = result["arms"]
    if not isinstance(arms, dict) or set(arms) != {"left", "right"}:
        raise FullTablePickError("arms必须且只能包含left和right")
    for arm_name in ("left", "right"):
        arm = arms[arm_name]
        if not isinstance(arm, dict) or set(arm) != _ARM_FIELDS:
            raise FullTablePickError(
                "arms.{}必须且只能包含grid、handeye和record_dir".format(
                    arm_name
                )
            )
        for field in ("grid", "handeye", "record_dir"):
            arm[field] = _absolute_path(
                arm[field], "arms.{}.{}".format(arm_name, field)
            )

    routing = result["routing"]
    if not isinstance(routing, dict) or set(routing) != _ROUTING_FIELDS:
        raise FullTablePickError(
            "routing必须且只能包含outside_policy、overlap_policy和tie_break_arm"
        )
    if routing["outside_policy"] != "reject":
        raise FullTablePickError("outside_policy必须为reject")
    if routing["overlap_policy"] != "larger_barycentric_margin":
        raise FullTablePickError(
            "overlap_policy必须为larger_barycentric_margin"
        )
    if routing["tie_break_arm"] not in ("left", "right"):
        raise FullTablePickError("tie_break_arm必须为left或right")

    return result


def _validate_candidate_plan(plan, expected_arm):
    if not isinstance(plan, dict):
        raise FullTablePickError("{}臂规划结果必须是字典".format(expected_arm))
    if plan.get("arm") != expected_arm:
        raise FullTablePickError(
            "{}臂规划结果arm字段不匹配".format(expected_arm)
        )
    weights = plan.get("barycentric_weights")
    if not isinstance(weights, (list, tuple)) or len(weights) != 3:
        raise FullTablePickError(
            "{}臂规划结果缺少三个重心权重".format(expected_arm)
        )
    normalized = [
        _number(value, "{}.barycentric_weights[{}]".format(expected_arm, index))
        for index, value in enumerate(weights)
    ]
    if any(value < -1e-9 or value > 1.0 + 1e-9 for value in normalized):
        raise FullTablePickError(
            "{}臂规划结果包含网格外重心权重，拒绝外推".format(expected_arm)
        )
    if abs(sum(normalized) - 1.0) > 1e-6:
        raise FullTablePickError(
            "{}臂规划结果重心权重之和必须为1".format(expected_arm)
        )
    result = copy.deepcopy(plan)
    result["barycentric_weights"] = normalized
    return result, max(0.0, min(normalized))


def _try_candidate_plan(arm_name, snapshot, config, planner_fn):
    try:
        plan = planner_fn(
            arm_name,
            copy.deepcopy(snapshot),
            copy.deepcopy(config["arms"][arm_name]),
        )
    except Exception as exc:
        if exc.__class__.__name__ == "DynamicPenPickError":
            return None, None, str(exc)
        raise FullTablePickError(
            "{}臂规划失败：{}".format(arm_name, exc)
        ) from exc
    validated, margin = _validate_candidate_plan(plan, arm_name)
    return validated, margin, None


def route_target(snapshot, config, planner_fn):
    """按桌面安全区、物理左右和真实九点可达余量选择唯一机械臂。"""
    if not callable(planner_fn):
        raise FullTablePickError("planner_fn必须可调用")
    normalized_config = validate_dispatch_config(config)
    if normalized_config["status"] != "ready":
        raise FullTablePickError("全桌调度配置status必须为ready")
    normalized_snapshot = scan_pen_to_snapshot(snapshot)
    grasp = normalized_snapshot["pens"][0]["grasp_center_common_m"]
    target = [grasp[0], grasp[2]]
    if not _point_in_polygon(
        target, normalized_config["table_polygon_common_m"]
    ):
        raise FullTablePickError("视觉目标位于桌面安全多边形外，拒绝规划")

    candidates = {}
    margins = {}
    overlap = _point_in_polygon(
        target, normalized_config["overlap_polygon_common_m"]
    )
    if overlap:
        failures = {}
        for arm_name in ("left", "right"):
            plan, margin, failure = _try_candidate_plan(
                arm_name, normalized_snapshot, normalized_config, planner_fn
            )
            if plan is not None:
                candidates[arm_name] = plan
                margins[arm_name] = margin
            else:
                failures[arm_name] = failure
        if not candidates:
            raise FullTablePickError(
                "目标位于重叠区但不在任一已示教九点网格内，拒绝外推"
            )
        if len(candidates) == 1:
            selected = next(iter(candidates))
            reason = "overlap_only_{}_reachable".format(selected)
        else:
            difference = margins["left"] - margins["right"]
            if abs(difference) <= 1e-6:
                selected = normalized_config["routing"]["tie_break_arm"]
                reason = "overlap_tie_break_{}".format(selected)
            elif difference > 0.0:
                selected = "left"
                reason = "overlap_larger_barycentric_margin_left"
            else:
                selected = "right"
                reason = "overlap_larger_barycentric_margin_right"
    else:
        smaller_side = target[0] <= normalized_config["split_value_m"]
        left_is_smaller = (
            normalized_config["left_side_relation"] == "smaller_x"
        )
        selected = "left" if smaller_side == left_is_smaller else "right"
        plan, margin, failure = _try_candidate_plan(
            selected, normalized_snapshot, normalized_config, planner_fn
        )
        if plan is None:
            raise FullTablePickError(
                "目标属于{}臂独占区但位于该臂已示教九点网格外，拒绝换臂或外推".format(
                    selected
                )
            )
        candidates[selected] = plan
        margins[selected] = margin
        reason = "{}_exclusive".format(selected)

    return {
        "selected_arm": selected,
        "reason": reason,
        "candidate_plans": copy.deepcopy(candidates),
        "target_common_m": list(target),
    }


def _load_dynamic_module():
    source = Path(__file__).with_name("dynamic_pen_pick.py")
    specification = importlib.util.spec_from_file_location(
        "robotac_arm_dynamic_pen_pick_full_table", source
    )
    if specification is None or specification.loader is None:
        raise FullTablePickError("无法加载现有dynamic_pen_pick规划器")
    module = importlib.util.module_from_spec(specification)
    try:
        specification.loader.exec_module(module)
    except Exception as exc:
        raise FullTablePickError(
            "无法加载现有dynamic_pen_pick规划器：{}".format(exc)
        ) from exc
    return module


def _read_json_file(path, label):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FullTablePickError("无法读取{}：{}".format(label, path)) from exc
    if not isinstance(value, dict):
        raise FullTablePickError("{}顶层必须是字典".format(label))
    return value


def _read_yaml_file(path, label):
    yaml_module = _yaml_module()
    try:
        value = yaml_module.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml_module.YAMLError) as exc:
        raise FullTablePickError("无法读取{}：{}".format(label, path)) from exc
    if not isinstance(value, dict):
        raise FullTablePickError("{}顶层必须是字典".format(label))
    return value


def build_parser():
    parser = argparse.ArgumentParser(
        description="ROBOTAC双臂全桌面单笔抓取安全入口"
    )
    parser.add_argument("--config", required=True, help="全桌调度配置YAML")
    parser.add_argument("--scan", required=True, help="三视角单笔扫描JSON")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("plan", help="只离线规划，绝不打开机械臂串口")
    for command in ("hover", "grasp"):
        action = subparsers.add_parser(command)
        action.add_argument(
            "--execute", action="store_true", help="显式允许真机执行"
        )
    return parser


def _print_json(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _confirm_once(input_fn, prompt):
    if input_fn is input and not sys.stdin.isatty():
        raise FullTablePickError("真机运动需要交互式终端确认")
    if str(input_fn(prompt)).strip().lower() != "y":
        raise FullTablePickError("操作员取消，未打开机械臂串口")


def _mercury_factory_after_confirmation():
    try:
        from pymycobot import Mercury
    except ImportError as exc:
        raise FullTablePickError("缺少pymycobot，无法执行机械臂动作") from exc
    return Mercury


def main(
    argv=None,
    input_fn=input,
    arm_factory=None,
    dynamic_module=None,
):
    args = build_parser().parse_args(argv)
    try:
        config = load_dispatch_config(args.config)
        scan = _read_json_file(args.scan, "三视角扫描JSON")
        dynamic = dynamic_module or _load_dynamic_module()
        runtime = {}

        def planner(arm_name, snapshot, arm_config):
            try:
                grid = dynamic.load_grid(
                    arm_config["grid"], require_complete=True
                )
            except Exception as exc:
                raise FullTablePickError(
                    "无法读取{}臂九点网格：{}".format(arm_name, exc)
                ) from exc
            handeye = _read_yaml_file(
                arm_config["handeye"], "{}臂手眼标定YAML".format(arm_name)
            )
            runtime[arm_name] = {
                "grid": grid,
                "handeye": handeye,
                "record_dir": arm_config["record_dir"],
            }
            return dynamic.build_dynamic_plan(snapshot, handeye, grid)

        routed = route_target(scan, config, planner)
        selected = routed["selected_arm"]
        selected_plan = routed["candidate_plans"][selected]
        planned = {
            "result": "planned",
            "command": args.command,
            "execute": bool(getattr(args, "execute", False)),
            "selected_arm": selected,
            "reason": routed["reason"],
            "target_common_m": routed["target_common_m"],
            "candidate_plans": routed["candidate_plans"],
        }
        if args.command == "plan" or not getattr(args, "execute", False):
            _print_json(planned)
            return 0

        _confirm_once(
            input_fn,
            "确认仅执行{}臂{}、路径无遮挡并看守急停？输入 y：".format(
                selected, args.command
            ),
        )
        factory = arm_factory or _mercury_factory_after_confirmation()
        selected_runtime = runtime[selected]
        device = selected_runtime["grid"].get("device")
        if not isinstance(device, str) or not device:
            raise FullTablePickError("{}臂网格缺少有效device".format(selected))
        opened_arm = [None]

        def stop_opened_arm():
            arm = opened_arm[0]
            if arm is None:
                return
            stopper = getattr(arm, "stop", None)
            if callable(stopper):
                try:
                    stopper()
                except Exception:
                    pass

        def selected_factory(requested_device):
            if requested_device != device:
                raise FullTablePickError(
                    "执行器请求了非选中机械臂设备{}".format(requested_device)
                )
            if opened_arm[0] is not None:
                return opened_arm[0]
            arm = factory(device)
            try:
                dynamic._safe_feedback(arm)
            except Exception as exc:
                stopper = getattr(arm, "stop", None)
                if callable(stopper):
                    try:
                        stopper()
                    except Exception:
                        pass
                raise FullTablePickError(
                    "{}臂执行前状态异常：{}".format(selected, exc)
                ) from exc
            opened_arm[0] = arm
            return arm

        executor = (
            dynamic.execute_dynamic_hover
            if args.command == "hover"
            else dynamic.execute_dynamic_grasp
        )
        try:
            result = executor(
                selected_plan,
                selected_runtime["grid"],
                selected_factory,
                input_fn=lambda _prompt: "y",
                record_dir=Path(selected_runtime["record_dir"]),
            )
        finally:
            stop_opened_arm()
        _print_json(
            {
                "result": "executed",
                "selected_arm": selected,
                "command": args.command,
                "execution": result,
            }
        )
        return 0
    except FullTablePickError as exc:
        print("[FAIL] {}".format(exc))
        return 1
    except Exception as exc:
        print("[FAIL] 全桌抓取失败：{}".format(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
