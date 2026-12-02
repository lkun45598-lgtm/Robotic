#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ROBOTAC双臂九点视觉动态抓取。

本文件的几何与配置函数不依赖ROS、pymycobot或Ultralytics，便于在Windows
电脑端直接测试。真机相关模块只会在执行运动命令时延迟导入。
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


BASE_NODE_LABELS = tuple("r{}c{}".format(row, col) for row in range(3) for col in range(3))
EXTENSION_NODE_LABELS = ("o0", "o1", "o2")
# 兼容已有调用方和测试；版本1语义保持不变。
NODE_LABELS = BASE_NODE_LABELS

# 每个方格沿左上至右下对角线划分，共八个三角形。
BASE_TRIANGLES = (
    ("r0c0", "r0c1", "r1c1"),
    ("r0c0", "r1c1", "r1c0"),
    ("r0c1", "r0c2", "r1c2"),
    ("r0c1", "r1c2", "r1c1"),
    ("r1c0", "r1c1", "r2c1"),
    ("r1c0", "r2c1", "r2c0"),
    ("r1c1", "r1c2", "r2c2"),
    ("r1c1", "r2c2", "r2c1"),
)
# 兼容已有调用方和测试；版本1语义保持不变。
TRIANGLES = BASE_TRIANGLES

EXTENSION_TRIANGLES = {
    "left": (
        ("r0c2", "o0", "o1"),
        ("r0c2", "o1", "r1c2"),
        ("r1c2", "o1", "o2"),
        ("r1c2", "o2", "r2c2"),
    ),
    "right": (
        ("o0", "r0c0", "r1c0"),
        ("o0", "r1c0", "o1"),
        ("o1", "r1c0", "r2c0"),
        ("o1", "r2c0", "o2"),
    ),
}


def _grid_triangles(grid):
    """返回配置版本实际允许的三角形拓扑。"""
    if grid.get("schema_version") == 1:
        return BASE_TRIANGLES
    if grid.get("schema_version") == 2 and grid.get("arm") in EXTENSION_TRIANGLES:
        return BASE_TRIANGLES + EXTENSION_TRIANGLES[grid["arm"]]
    raise DynamicPenPickError("网格版本或机械臂无效，无法确定三角形")


def _merged_grid_nodes(grid):
    """返回基础与扩展节点的只读合并副本。"""
    nodes = dict(grid.get("nodes", {}))
    if grid.get("schema_version") == 2:
        for label, node in grid.get("extension_nodes", {}).items():
            if label in nodes:
                raise DynamicPenPickError("扩展节点与基础节点标签重复")
            nodes[label] = node
    return nodes


def _node_storage_key(grid, node_label):
    """严格判断示教标签应写入哪个节点映射。"""
    if node_label in BASE_NODE_LABELS:
        return "nodes"
    if grid.get("schema_version") == 2 and node_label in EXTENSION_NODE_LABELS:
        return "extension_nodes"
    allowed = list(BASE_NODE_LABELS)
    if grid.get("schema_version") == 2:
        allowed.extend(EXTENSION_NODE_LABELS)
    raise DynamicPenPickError("节点必须为{}之一".format(",".join(allowed)))


class DynamicPenPickError(RuntimeError):
    """配置、视觉目标或执行状态不满足要求。"""


def _yaml_module():
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - 仅机器人缺依赖时触发
        raise DynamicPenPickError("缺少PyYAML，无法读取九点配置") from exc
    return yaml


def _number(value, name):
    if isinstance(value, bool):
        raise DynamicPenPickError("{}必须是有限数值".format(name))
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise DynamicPenPickError("{}必须是有限数值".format(name)) from exc
    if not math.isfinite(result):
        raise DynamicPenPickError("{}必须是有限数值".format(name))
    return result


def _positive(value, name, allow_zero=False):
    result = _number(value, name)
    if result < 0.0 or (not allow_zero and result == 0.0):
        raise DynamicPenPickError("{}必须{}0".format(name, "大于等于" if allow_zero else "大于"))
    return result


def _vector(value, length, name):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise DynamicPenPickError("{}必须包含{}个数值".format(name, length))
    return [_number(item, "{}[{}]".format(name, index)) for index, item in enumerate(value)]


def _wrapped_angle_distance(a, b):
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def load_grid(path, require_complete=False):
    """读取并验证九点配置。"""
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as handle:
            data = _yaml_module().safe_load(handle)
    except OSError as exc:
        raise DynamicPenPickError("无法读取九点配置：{}".format(source)) from exc
    return validate_grid(data, require_complete=require_complete)


def atomic_write_grid(path, grid):
    """在目标目录内写临时文件并原子替换，避免中断时损坏示教数据。"""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    normalized = validate_grid(grid, require_complete=False)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".{}-".format(destination.name), suffix=".tmp", dir=str(destination.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            _yaml_module().safe_dump(
                normalized,
                handle,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(destination))
    except Exception:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return destination


def initialize_overlap_grid(grid):
    """由完整版本1网格生成不含示教数据的版本2工作副本。"""
    normalized = validate_grid(grid, require_complete=True)
    if normalized["schema_version"] != 1:
        raise DynamicPenPickError("只能从完整schema_version 1网格初始化扩展网格")
    result = copy.deepcopy(normalized)
    result["schema_version"] = 2
    result["status"] = "collecting"
    result["extension_nodes"] = {
        label: {} for label in EXTENSION_NODE_LABELS
    }
    result["extension_triangles"] = [
        list(triangle) for triangle in EXTENSION_TRIANGLES[result["arm"]]
    ]
    return validate_grid(result, require_complete=False)


def validate_grid(grid, require_complete=False):
    """规范化九点配置；返回深拷贝，绝不修改调用方数据。"""
    if not isinstance(grid, dict):
        raise DynamicPenPickError("九点配置必须是YAML字典")
    result = copy.deepcopy(grid)

    schema_version = result.get("schema_version")
    if type(schema_version) is not int or schema_version not in (1, 2):
        raise DynamicPenPickError("九点配置schema_version必须为1或2")
    if schema_version == 1 and (
        "extension_nodes" in result or "extension_triangles" in result
    ):
        raise DynamicPenPickError("schema_version 1不得包含扩展节点或扩展三角形")
    arm = result.get("arm")
    devices = {"left": "/dev/left_arm", "right": "/dev/right_arm"}
    lift_directions = {"left": "negative", "right": "positive"}
    if arm not in devices:
        raise DynamicPenPickError("arm必须为left或right")
    if result.get("device") != devices[arm]:
        raise DynamicPenPickError(
            "{}臂设备必须为{}".format(arm, devices[arm])
        )
    if result.get("table_plane_axes") != ["x", "z"]:
        raise DynamicPenPickError("桌面平面轴必须为X-Z")
    if result.get("table_normal_axis") != "y":
        raise DynamicPenPickError("桌面法向轴必须为Y")
    if result.get("lift_direction") != lift_directions[arm]:
        raise DynamicPenPickError(
            "{}臂抬升必须沿Y{}方向".format(
                arm, "负" if lift_directions[arm] == "negative" else "正"
            )
        )

    result["status"] = str(result.get("status", "collecting"))
    result["snapshot_max_age_s"] = _positive(
        result.get("snapshot_max_age_s", 300.0), "snapshot_max_age_s"
    )
    result["min_triangle_area_m2"] = _positive(
        result.get("min_triangle_area_m2", 1e-5), "min_triangle_area_m2"
    )
    result["min_lift_delta_y_mm"] = _positive(
        result.get("min_lift_delta_y_mm", 35.0), "min_lift_delta_y_mm"
    )
    result["max_lift_drift_xz_mm"] = _positive(
        result.get("max_lift_drift_xz_mm", 10.0), "max_lift_drift_xz_mm", allow_zero=True
    )
    result["orientation_tolerance_deg"] = _positive(
        result.get("orientation_tolerance_deg", 15.0), "orientation_tolerance_deg"
    )
    result["barycentric_tolerance"] = _positive(
        result.get("barycentric_tolerance", 1e-6), "barycentric_tolerance", allow_zero=True
    )
    result["grasp_depth_fraction"] = _positive(
        result.get("grasp_depth_fraction", 0.60), "grasp_depth_fraction"
    )
    if result["grasp_depth_fraction"] > 1.0:
        raise DynamicPenPickError("grasp_depth_fraction必须在0到1之间")
    result["post_grasp_lift_extension_fraction"] = _positive(
        result.get("post_grasp_lift_extension_fraction", 0.80),
        "post_grasp_lift_extension_fraction",
        allow_zero=True,
    )
    if result["post_grasp_lift_extension_fraction"] > 1.0:
        raise DynamicPenPickError("post_grasp_lift_extension_fraction必须在0到1之间")

    motion = result.get("motion")
    if not isinstance(motion, dict):
        raise DynamicPenPickError("缺少motion配置")
    motion["speed"] = int(_positive(motion.get("speed", 1), "motion.speed"))
    if not 1 <= motion["speed"] <= 100:
        raise DynamicPenPickError("motion.speed必须在1到100之间")
    motion["timeout_s"] = _positive(motion.get("timeout_s", 25.0), "motion.timeout_s")
    motion["joint_arrival_tolerance_deg"] = _positive(
        motion.get("joint_arrival_tolerance_deg", 1.5), "motion.joint_arrival_tolerance_deg"
    )
    motion["sample_cartesian_tolerance_mm"] = _positive(
        motion.get("sample_cartesian_tolerance_mm", 12.0), "motion.sample_cartesian_tolerance_mm"
    )

    gripper = result.get("gripper")
    if not isinstance(gripper, dict):
        raise DynamicPenPickError("缺少gripper配置")
    for key in ("mode", "open_value", "close_value", "speed"):
        gripper[key] = int(_number(gripper.get(key), "gripper.{}".format(key)))
    if not 1 <= gripper["speed"] <= 100:
        raise DynamicPenPickError("gripper.speed必须在1到100之间")

    limits = result.get("joint_limits_deg")
    if limits is not None:
        if not isinstance(limits, (list, tuple)) or len(limits) != 6:
            raise DynamicPenPickError("joint_limits_deg必须包含六组关节限位")
        limits = [_vector(pair, 2, "joint_limits_deg[{}]".format(i)) for i, pair in enumerate(limits)]
        for index, pair in enumerate(limits):
            if pair[0] >= pair[1]:
                raise DynamicPenPickError("J{}关节最小值必须小于最大值".format(index + 1))
        result["joint_limits_deg"] = limits
    elif require_complete:
        raise DynamicPenPickError("完整九点配置缺少真机关节限位")

    safe_transfer = result.get("safe_transfer")
    if safe_transfer is not None:
        result["safe_transfer"] = _normalize_waypoint(safe_transfer, "safe_transfer")
    elif require_complete:
        raise DynamicPenPickError("完整九点配置缺少safe_transfer")

    nodes = result.get("nodes", {})
    if not isinstance(nodes, dict):
        raise DynamicPenPickError("nodes必须是字典")
    unknown = sorted(set(nodes) - set(NODE_LABELS))
    if unknown:
        raise DynamicPenPickError("发现未知九点节点：{}".format(",".join(unknown)))
    if require_complete and set(nodes) != set(NODE_LABELS):
        missing = [label for label in NODE_LABELS if label not in nodes]
        raise DynamicPenPickError("九点配置不完整，缺少：{}".format(",".join(missing)))

    normalized_nodes = {}
    reference_rpy = None
    for label in NODE_LABELS:
        if label not in nodes:
            continue
        raw_node = nodes[label]
        if not isinstance(raw_node, dict):
            raise DynamicPenPickError("{}节点必须是字典".format(label))
        node = copy.deepcopy(raw_node)
        node["snapshot_file"] = str(node.get("snapshot_file", ""))
        if require_complete and not node["snapshot_file"]:
            raise DynamicPenPickError("{}缺少snapshot_file".format(label))
        if node.get("visual_target_arm_m") is not None:
            node["visual_target_arm_m"] = _vector(
                node.get("visual_target_arm_m"), 3, "{}.visual_target_arm_m".format(label)
            )
        elif require_complete:
            raise DynamicPenPickError("{}缺少visual_target_arm_m".format(label))
        if node.get("grasp") is not None:
            node["grasp"] = _normalize_waypoint(node.get("grasp"), "{}.grasp".format(label))
        elif require_complete:
            raise DynamicPenPickError("{}缺少grasp示教点".format(label))
        if node.get("lift") is not None:
            node["lift"] = _normalize_waypoint(node.get("lift"), "{}.lift".format(label))
        elif require_complete:
            raise DynamicPenPickError("{}缺少lift示教点".format(label))

        if node.get("grasp") is not None and node.get("lift") is not None:
            grasp_coords = node["grasp"]["coords_mm_deg"]
            lift_coords = node["lift"]["coords_mm_deg"]
            direction_sign = -1.0 if result["lift_direction"] == "negative" else 1.0
            lift_delta = direction_sign * (lift_coords[1] - grasp_coords[1])
            if lift_delta < result["min_lift_delta_y_mm"]:
                raise DynamicPenPickError(
                    "{}抬升点必须沿Y{}方向至少{:.1f}毫米".format(
                        label,
                        "负" if result["lift_direction"] == "negative" else "正",
                        result["min_lift_delta_y_mm"],
                    )
                )
            if max(abs(lift_coords[i] - grasp_coords[i]) for i in (0, 2)) > result["max_lift_drift_xz_mm"]:
                raise DynamicPenPickError("{}抬升时X/Z漂移超过允许值".format(label))

        for stage in ("grasp", "lift"):
            if node.get(stage) is None:
                continue
            rpy = node[stage]["coords_mm_deg"][3:6]
            if reference_rpy is None:
                reference_rpy = rpy
            if max(_wrapped_angle_distance(a, b) for a, b in zip(rpy, reference_rpy)) > result["orientation_tolerance_deg"]:
                raise DynamicPenPickError("{}的{}末端姿态超出容差".format(label, stage))
        normalized_nodes[label] = node
    result["nodes"] = normalized_nodes

    normalized_extension_nodes = {}
    if schema_version == 2:
        extension_nodes = result.get("extension_nodes")
        if not isinstance(extension_nodes, dict):
            raise DynamicPenPickError("schema_version 2缺少extension_nodes字典")
        if set(extension_nodes) != set(EXTENSION_NODE_LABELS):
            raise DynamicPenPickError("扩展节点必须且只能包含o0、o1、o2")
        expected_triangles = EXTENSION_TRIANGLES[arm]
        raw_triangles = result.get("extension_triangles")
        if not isinstance(raw_triangles, (list, tuple)):
            raise DynamicPenPickError("schema_version 2缺少扩展三角形")
        try:
            actual_triangles = tuple(tuple(triangle) for triangle in raw_triangles)
        except TypeError as exc:
            raise DynamicPenPickError("扩展三角形格式无效") from exc
        if actual_triangles != expected_triangles:
            raise DynamicPenPickError("扩展三角形必须使用{}臂固定拓扑".format(arm))
        result["extension_triangles"] = [list(item) for item in expected_triangles]

        for label in EXTENSION_NODE_LABELS:
            raw_node = extension_nodes[label]
            if not isinstance(raw_node, dict):
                raise DynamicPenPickError("{}节点必须是字典".format(label))
            if not raw_node and not require_complete:
                normalized_extension_nodes[label] = {}
                continue
            node = copy.deepcopy(raw_node)
            node["snapshot_file"] = str(node.get("snapshot_file", ""))
            if require_complete and not node["snapshot_file"]:
                raise DynamicPenPickError("{}缺少snapshot_file".format(label))
            if node.get("visual_target_arm_m") is not None:
                node["visual_target_arm_m"] = _vector(
                    node.get("visual_target_arm_m"),
                    3,
                    "{}.visual_target_arm_m".format(label),
                )
            elif require_complete:
                raise DynamicPenPickError("{}缺少visual_target_arm_m".format(label))
            for stage in ("grasp", "lift"):
                if node.get(stage) is not None:
                    node[stage] = _normalize_waypoint(
                        node.get(stage), "{}.{}".format(label, stage)
                    )
                elif require_complete:
                    raise DynamicPenPickError("{}缺少{}示教点".format(label, stage))

            if node.get("grasp") is not None and node.get("lift") is not None:
                grasp_coords = node["grasp"]["coords_mm_deg"]
                lift_coords = node["lift"]["coords_mm_deg"]
                direction_sign = -1.0 if result["lift_direction"] == "negative" else 1.0
                lift_delta = direction_sign * (lift_coords[1] - grasp_coords[1])
                if lift_delta < result["min_lift_delta_y_mm"]:
                    raise DynamicPenPickError(
                        "{}抬升点必须沿Y{}方向至少{:.1f}毫米".format(
                            label,
                            "负" if result["lift_direction"] == "negative" else "正",
                            result["min_lift_delta_y_mm"],
                        )
                    )
                if max(
                    abs(lift_coords[index] - grasp_coords[index])
                    for index in (0, 2)
                ) > result["max_lift_drift_xz_mm"]:
                    raise DynamicPenPickError("{}抬升时X/Z漂移超过允许值".format(label))

            for stage in ("grasp", "lift"):
                if node.get(stage) is None:
                    continue
                rpy = node[stage]["coords_mm_deg"][3:6]
                if reference_rpy is None:
                    reference_rpy = rpy
                if max(
                    _wrapped_angle_distance(a, b)
                    for a, b in zip(rpy, reference_rpy)
                ) > result["orientation_tolerance_deg"]:
                    raise DynamicPenPickError(
                        "{}的{}末端姿态超出容差".format(label, stage)
                    )
            normalized_extension_nodes[label] = node
        result["extension_nodes"] = normalized_extension_nodes

    if limits is not None:
        waypoints = []
        if result.get("safe_transfer") is not None:
            waypoints.append(("safe_transfer", result["safe_transfer"]))
        for label, node in _merged_grid_nodes(result).items():
            for stage in ("grasp", "lift"):
                if node.get(stage) is not None:
                    waypoints.append(("{}.{}".format(label, stage), node[stage]))
        for name, waypoint in waypoints:
            for index, angle in enumerate(waypoint["angles_deg"]):
                low, high = limits[index]
                if not low <= angle <= high:
                    raise DynamicPenPickError("{}的J{}目标超过真机关节限位".format(name, index + 1))

    if require_complete:
        merged_nodes = _merged_grid_nodes(result)
        for triangle in _grid_triangles(result):
            points = [_node_plane_point(merged_nodes[label]) for label in triangle]
            if _double_triangle_area(points[0], points[1], points[2]) / 2.0 < result["min_triangle_area_m2"]:
                raise DynamicPenPickError("三角形{}面积过小".format("/".join(triangle)))

    return result


def _normalize_waypoint(value, name):
    if not isinstance(value, dict):
        raise DynamicPenPickError("{}必须是字典".format(name))
    waypoint = copy.deepcopy(value)
    waypoint["angles_deg"] = _vector(waypoint.get("angles_deg"), 6, "{}.angles_deg".format(name))
    waypoint["coords_mm_deg"] = _vector(
        waypoint.get("coords_mm_deg"), 6, "{}.coords_mm_deg".format(name)
    )
    return waypoint


def _node_plane_point(node):
    target = node["visual_target_arm_m"]
    return [target[0], target[2]]


def _double_triangle_area(a, b, c):
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))


def barycentric_weights(point, vertices):
    """计算二维点相对三角形的重心坐标。"""
    p = _vector(point, 2, "point")
    if not isinstance(vertices, (list, tuple)) or len(vertices) != 3:
        raise DynamicPenPickError("vertices必须包含三个二维点")
    a, b, c = [_vector(vertex, 2, "vertex") for vertex in vertices]
    denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(denominator) <= 1e-15:
        raise DynamicPenPickError("三角形退化，无法插值")
    w0 = ((b[1] - c[1]) * (p[0] - c[0]) + (c[0] - b[0]) * (p[1] - c[1])) / denominator
    w1 = ((c[1] - a[1]) * (p[0] - c[0]) + (a[0] - c[0]) * (p[1] - c[1])) / denominator
    return [w0, w1, 1.0 - w0 - w1]


def locate_triangle(point_xz_m, grid):
    """返回覆盖目标的三角形标签和重心权重；禁止网格外外推。"""
    target = _vector(point_xz_m, 2, "point_xz_m")
    normalized = validate_grid(grid, require_complete=True)
    tolerance = normalized["barycentric_tolerance"]
    nodes = _merged_grid_nodes(normalized)
    for triangle in _grid_triangles(normalized):
        vertices = [_node_plane_point(nodes[label]) for label in triangle]
        weights = barycentric_weights(target, vertices)
        if all(-tolerance <= weight <= 1.0 + tolerance for weight in weights):
            clipped = [0.0 if abs(weight) <= tolerance else 1.0 if abs(weight - 1.0) <= tolerance else weight for weight in weights]
            total = sum(clipped)
            return triangle, [weight / total for weight in clipped]
    raise DynamicPenPickError("视觉目标位于已示教九点网格外，拒绝外推")


def interpolate_waypoint(stage, triangle, weights, grid):
    """在已定位三角形内插值六关节目标和对应末端参考坐标。"""
    if stage not in ("grasp", "lift"):
        raise DynamicPenPickError("插值阶段必须为grasp或lift")
    normalized = validate_grid(grid, require_complete=True)
    if not isinstance(triangle, (list, tuple)) or len(triangle) != 3:
        raise DynamicPenPickError("triangle必须包含三个节点")
    triangle = tuple(triangle)
    if triangle not in _grid_triangles(normalized):
        raise DynamicPenPickError("triangle不是网格的有效三角形")
    nodes = _merged_grid_nodes(normalized)
    if any(label not in nodes for label in triangle):
        raise DynamicPenPickError("triangle包含未知节点")
    weight_values = _vector(weights, 3, "weights")
    if abs(sum(weight_values) - 1.0) > 1e-6:
        raise DynamicPenPickError("重心权重之和必须为1")

    angles = [0.0] * 6
    coords = [0.0] * 6
    for label, weight in zip(triangle, weight_values):
        waypoint = nodes[label][stage]
        for index in range(6):
            angles[index] += weight * waypoint["angles_deg"][index]
            coords[index] += weight * waypoint["coords_mm_deg"][index]
    return {
        "stage": stage,
        "resolved": True,
        "source_nodes": list(triangle),
        "weights": weight_values,
        "angles_deg": angles,
        "sample_coords_mm_deg": coords,
    }


def _waypoint_along_grasp_path(lift, grasp, fraction, stage):
    """沿示教抬升点到完整抓取点的关节轨迹生成执行点；负比例继续向上抬升。"""
    start_angles = _vector(lift.get("angles_deg"), 6, "lift.angles_deg")
    end_angles = _vector(grasp.get("angles_deg"), 6, "grasp.angles_deg")
    start_coords = _vector(lift.get("sample_coords_mm_deg"), 6, "lift.sample_coords_mm_deg")
    end_coords = _vector(grasp.get("sample_coords_mm_deg"), 6, "grasp.sample_coords_mm_deg")
    return {
        "stage": stage,
        "resolved": True,
        "source_nodes": list(grasp.get("source_nodes", [])),
        "weights": list(grasp.get("weights", [])),
        "angles_deg": [
            start + fraction * (end - start)
            for start, end in zip(start_angles, end_angles)
        ],
        "sample_coords_mm_deg": [
            start + fraction * (end - start)
            for start, end in zip(start_coords, end_coords)
        ],
    }


def record_safe_transfer(grid, feedback, joint_limits):
    """把当前真机姿态登记为跨区安全转移点，并保存真实关节限位。"""
    normalized = validate_grid(grid, require_complete=False)
    if not isinstance(feedback, dict):
        raise DynamicPenPickError("机械臂反馈必须是字典")
    normalized["safe_transfer"] = {
        "angles_deg": _vector(feedback.get("angles_deg"), 6, "安全姿态关节反馈"),
        "coords_mm_deg": _vector(feedback.get("coords_mm_deg"), 6, "安全姿态坐标反馈"),
    }
    if not isinstance(joint_limits, (list, tuple)) or len(joint_limits) != 6:
        raise DynamicPenPickError("必须读取六组真机关节限位")
    normalized["joint_limits_deg"] = [
        _vector(pair, 2, "J{}限位".format(index + 1))
        for index, pair in enumerate(joint_limits)
    ]
    return validate_grid(normalized, require_complete=False)


def record_node_stage(
    grid,
    node_label,
    stage,
    feedback,
    snapshot_file=None,
    visual_target_arm_m=None,
):
    """记录一个节点的抓取或抬升关节姿态。抓取阶段同时绑定视觉快照。"""
    if stage not in ("grasp", "lift"):
        raise DynamicPenPickError("示教阶段必须为grasp或lift")
    if not isinstance(feedback, dict):
        raise DynamicPenPickError("机械臂反馈必须是字典")
    normalized = validate_grid(grid, require_complete=False)
    storage_key = _node_storage_key(normalized, node_label)
    nodes = normalized.setdefault(storage_key, {})
    node = copy.deepcopy(nodes.get(node_label, {}))
    if stage == "grasp":
        if not snapshot_file:
            raise DynamicPenPickError("grasp示教必须绑定视觉快照")
        node["snapshot_file"] = str(snapshot_file)
        node["visual_target_arm_m"] = _vector(
            visual_target_arm_m, 3, "visual_target_arm_m"
        )
    elif not node.get("grasp"):
        raise DynamicPenPickError("{}必须先记录grasp再记录lift".format(node_label))
    node[stage] = {
        "angles_deg": _vector(feedback.get("angles_deg"), 6, "{}关节反馈".format(stage)),
        "coords_mm_deg": _vector(feedback.get("coords_mm_deg"), 6, "{}坐标反馈".format(stage)),
    }
    nodes[node_label] = node
    return validate_grid(normalized, require_complete=False)


_SHARED_MODULE = None
_SCAN_ADAPTER_MODULE = None


def _load_shared_module():
    global _SHARED_MODULE
    if _SHARED_MODULE is not None:
        return _SHARED_MODULE
    source = Path(__file__).with_name("single_pen_pick.py")
    specification = importlib.util.spec_from_file_location(
        "robotac_arm_single_pen_pick_shared_dynamic", source
    )
    if specification is None or specification.loader is None:
        raise DynamicPenPickError("无法加载现有单笔抓取公共接口")
    module = importlib.util.module_from_spec(specification)
    try:
        specification.loader.exec_module(module)
    except Exception as exc:
        raise DynamicPenPickError("加载现有单笔抓取公共接口失败：{}".format(exc)) from exc
    _SHARED_MODULE = module
    return module


def _load_scan_adapter_module():
    global _SCAN_ADAPTER_MODULE
    if _SCAN_ADAPTER_MODULE is not None:
        return _SCAN_ADAPTER_MODULE
    source = Path(__file__).with_name("dual_arm_full_table_pick.py")
    specification = importlib.util.spec_from_file_location(
        "robotac_arm_full_table_scan_adapter_dynamic", source
    )
    if specification is None or specification.loader is None:
        raise DynamicPenPickError("无法加载三视角扫描适配接口")
    module = importlib.util.module_from_spec(specification)
    try:
        specification.loader.exec_module(module)
    except Exception as exc:
        raise DynamicPenPickError(
            "加载三视角扫描适配接口失败：{}".format(exc)
        ) from exc
    _SCAN_ADAPTER_MODULE = module
    return module


def _normalize_visual_snapshot(value):
    if value.get("view") == "center":
        return value
    if "view" not in value and isinstance(value.get("views"), dict):
        return _load_scan_adapter_module().scan_pen_to_snapshot(value)
    return value


def _convert_shared_error(exc):
    if isinstance(exc, DynamicPenPickError):
        return exc
    return DynamicPenPickError(str(exc))


def _read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DynamicPenPickError("无法读取JSON：{}".format(path)) from exc
    if not isinstance(value, dict):
        raise DynamicPenPickError("JSON顶层必须是字典")
    return value


def _read_yaml(path):
    try:
        value = _yaml_module().safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DynamicPenPickError("无法读取YAML：{}".format(path)) from exc
    if not isinstance(value, dict):
        raise DynamicPenPickError("YAML顶层必须是字典")
    return value


def _validate_dynamic_handeye(handeye, expected_arm):
    if not isinstance(handeye, dict) or handeye.get("arm") != expected_arm:
        raise DynamicPenPickError("手眼YAML必须属于{}臂".format(expected_arm))
    matrix = handeye.get("camera_to_arm_target")
    if not isinstance(matrix, list) or len(matrix) != 4:
        raise DynamicPenPickError("手眼变换必须是4x4矩阵")
    converted = [_vector(row, 4, "camera_to_arm_target") for row in matrix]
    if any(
        abs(converted[3][index] - expected) > 1e-9
        for index, expected in enumerate((0.0, 0.0, 0.0, 1.0))
    ):
        raise DynamicPenPickError("手眼变换最后一行不是有效齐次坐标")
    statistics = handeye.get("statistics")
    if not isinstance(statistics, dict):
        raise DynamicPenPickError("手眼YAML缺少训练统计")
    train_count = int(_number(statistics.get("train_count"), "train_count"))
    ratio = _number(statistics.get("inlier_ratio"), "inlier_ratio")
    inlier_count = int(
        _number(
            statistics.get("inlier_count", round(train_count * ratio)),
            "inlier_count",
        )
    )
    maximum = _number(statistics.get("euclidean_max_m"), "euclidean_max_m")
    rmse = _number(statistics.get("euclidean_rmse_m", maximum), "euclidean_rmse_m")
    if (
        train_count < 16
        or inlier_count < 12
        or ratio < 0.75
        or rmse > 0.015
        or maximum > 0.02
    ):
        raise DynamicPenPickError("手眼训练质量未达到动态抓取门限")
    return converted


def _rounded(values):
    return [round(float(value), 12) for value in values]


def build_dynamic_plan(snapshot, handeye, grid, now=None):
    """将中心视角单笔三维坐标转换到目标机械臂并生成九点插值关节计划。"""
    normalized = validate_grid(grid, require_complete=True)
    shared = _load_shared_module()
    try:
        snapshot = _normalize_visual_snapshot(snapshot)
        matrix = _validate_dynamic_handeye(handeye, normalized["arm"])
        camera_point, snapshot_age = shared._validate_snapshot(
            snapshot, normalized["snapshot_max_age_s"], now
        )
        arm_point = shared._transform_point(matrix, camera_point)
    except Exception as exc:
        raise _convert_shared_error(exc) from exc
    arm_point = _rounded(arm_point)
    pen = snapshot["pens"][0]
    axis = _vector(pen.get("axis_common_unit"), 3, "axis_common_unit")
    triangle, weights = locate_triangle([arm_point[0], arm_point[2]], normalized)
    taught_grasp = interpolate_waypoint("grasp", triangle, weights, normalized)
    taught_lift = interpolate_waypoint("lift", triangle, weights, normalized)
    hover = copy.deepcopy(taught_lift)
    hover["stage"] = "hover"
    grasp = _waypoint_along_grasp_path(
        taught_lift,
        taught_grasp,
        normalized["grasp_depth_fraction"],
        "grasp",
    )
    lift = _waypoint_along_grasp_path(
        taught_lift,
        taught_grasp,
        -normalized["post_grasp_lift_extension_fraction"],
        "lift",
    )
    safe = {
        "stage": "safe_transfer",
        "resolved": True,
        "source_nodes": [],
        "weights": [],
        "angles_deg": list(normalized["safe_transfer"]["angles_deg"]),
        "sample_coords_mm_deg": list(normalized["safe_transfer"]["coords_mm_deg"]),
    }
    return {
        "version": 1,
        "arm": normalized["arm"],
        "solver": (
            "extended_barycentric_joint_interpolation"
            if normalized["schema_version"] == 2
            else "nine_point_barycentric_joint_interpolation"
        ),
        "snapshot_age_s": float(snapshot_age),
        "camera_point_common_m": _rounded(camera_point),
        "visual_target_arm_m": arm_point,
        "pen_axis_common_unit": axis,
        "pen_axis_policy": "record_only_position_first",
        "triangle": list(triangle),
        "barycentric_weights": weights,
        "grasp_depth_fraction": normalized["grasp_depth_fraction"],
        "post_grasp_lift_extension_fraction": normalized[
            "post_grasp_lift_extension_fraction"
        ],
        "joint_waypoints": {
            "safe_transfer": safe,
            "hover": hover,
            "grasp": grasp,
            "lift": lift,
            "taught_grasp": taught_grasp,
            "taught_lift": taught_lift,
        },
        "hover_ready": True,
        "grasp_ready": True,
    }


def build_parser():
    parser = argparse.ArgumentParser(description="ROBOTAC双臂九点视觉动态抓取")
    parser.add_argument("--grid", type=Path, required=True, help="双臂独立九点示教YAML")
    parser.add_argument(
        "--arm",
        choices=("left", "right"),
        help="仅在首次创建网格时选择机械臂；已有网格会核对该值",
    )
    parser.add_argument("--snapshot", type=Path, help="pen_yolo.py snapshot生成的JSON")
    parser.add_argument("--handeye", type=Path, help="对应机械臂的camera_to_arm.yaml")
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=Path("/home/elephant/robotac_records/task17/dynamic_pen_pick"),
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="只计算视觉动态关节计划")
    hover = commands.add_parser("hover", help="移动到目标上方，不下降、不合爪")
    hover.add_argument("--execute", action="store_true")
    grasp = commands.add_parser("grasp", help="执行安全转移、下降、合爪和抬升")
    grasp.add_argument("--execute", action="store_true")
    teach_safe = commands.add_parser("teach-safe", help="记录当前安全转移姿态和真机关节限位")
    teach_safe.add_argument("--execute", action="store_true")
    teach_node = commands.add_parser("teach-node", help="记录九点节点的grasp或lift姿态")
    teach_node.add_argument("--node", required=True)
    teach_node.add_argument("--stage", choices=("grasp", "lift"), required=True)
    teach_node.add_argument(
        "--snapshot-max-age-s",
        type=float,
        help="仅grasp示教时显式延长快照有效期；不影响正式自动抓取",
    )
    teach_node.add_argument("--execute", action="store_true")
    init_overlap = commands.add_parser(
        "init-overlap", help="从完整九点网格生成新的中心重叠工作网格"
    )
    init_overlap.add_argument("--output-grid", type=Path, required=True)
    commands.add_parser("validate-grid", help="离线验证九点配置是否完整")
    return parser


def _confirm(input_fn, prompt):
    if input_fn is input and not sys.stdin.isatty():
        raise DynamicPenPickError("真机运动需要交互式终端确认")
    if str(input_fn(prompt)).strip().lower() != "y":
        raise DynamicPenPickError("操作员未确认，未发送或继续运动")


def _stop_best_effort(arm):
    if arm is None:
        return
    stopper = getattr(arm, "stop", None)
    if callable(stopper):
        try:
            stopper()
        except Exception:
            pass


def _safe_feedback(arm):
    shared = _load_shared_module()
    try:
        return shared._safe_feedback(arm)
    except Exception as exc:
        raise _convert_shared_error(exc) from exc


def _runtime_joint_limits(arm):
    minimum = getattr(arm, "get_joint_min_angle", None)
    maximum = getattr(arm, "get_joint_max_angle", None)
    if not callable(minimum) or not callable(maximum):
        raise DynamicPenPickError("Mercury缺少关节限位读取接口")
    limits = []
    for joint_id in range(1, 7):
        low = _number(minimum(joint_id), "J{}最小限位".format(joint_id))
        high = _number(maximum(joint_id), "J{}最大限位".format(joint_id))
        if low >= high:
            raise DynamicPenPickError("J{}真机关节限位反馈无效".format(joint_id))
        limits.append([low, high])
    return limits


def _require_within_limits(target, limits, label):
    for index, angle in enumerate(target):
        low, high = limits[index]
        if not low <= angle <= high:
            raise DynamicPenPickError(
                "{}J{}目标{:.2f}度超过限位[{:.2f},{:.2f}]".format(
                    label, index + 1, angle, low, high
                )
            )


def _move_dynamic_waypoint(arm, waypoint, grid, label, runtime_limits=None):
    """仅用sync_send_angles执行，绝不调用Mercury笛卡尔运动接口。"""
    if not isinstance(waypoint, dict) or not waypoint.get("resolved"):
        raise DynamicPenPickError("{}缺少可执行关节目标".format(label))
    target = _vector(waypoint.get("angles_deg"), 6, "{}关节目标".format(label))
    _safe_feedback(arm)
    if runtime_limits is None:
        runtime_limits = _runtime_joint_limits(arm)
    _require_within_limits(target, runtime_limits, label)
    sender = getattr(arm, "sync_send_angles", None)
    if not callable(sender):
        raise DynamicPenPickError("Mercury缺少sync_send_angles")
    result = sender(target, grid["motion"]["speed"], grid["motion"]["timeout_s"])
    if result != 1:
        raise DynamicPenPickError(
            "{}未在时限内到位，sync_send_angles={!r}".format(label, result)
        )
    _stop_best_effort(arm)
    feedback = _safe_feedback(arm)
    joint_error = max(
        abs(actual - desired)
        for actual, desired in zip(feedback["angles_deg"], target)
    )
    tolerance = grid["motion"]["joint_arrival_tolerance_deg"]
    if joint_error > tolerance:
        raise DynamicPenPickError(
            "{}关节反馈最大误差{:.2f}度超过{:.2f}度".format(
                label, joint_error, tolerance
            )
        )
    result_feedback = dict(feedback)
    result_feedback["joint_max_error_deg"] = joint_error
    result_feedback["runtime_joint_limits_deg"] = runtime_limits
    return result_feedback


def _set_gripper(arm, grid, opened):
    policy = grid["gripper"]
    mode_setter = getattr(arm, "set_gripper_mode", None)
    value_setter = getattr(arm, "set_gripper_value", None)
    if not callable(mode_setter) or not callable(value_setter):
        raise DynamicPenPickError("Mercury缺少夹爪控制接口")
    mode_setter(policy["mode"])
    enabler = getattr(arm, "set_gripper_enabled", None)
    if callable(enabler):
        enabler(1)
    target = policy["open_value"] if opened else policy["close_value"]
    value_setter(target, policy["speed"])


def _atomic_json_record(record_dir, command, payload):
    directory = Path(record_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = directory / "dynamic_pen_{}_{}.json".format(command, stamp)
    temporary = destination.with_name(".{}.{}.tmp".format(destination.name, os.getpid()))
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(str(temporary), str(destination))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return destination


def execute_dynamic_hover(
    plan, grid, mercury_factory, input_fn=input, record_dir=Path("/tmp")
):
    normalized = validate_grid(grid, require_complete=True)
    if not plan.get("hover_ready"):
        raise DynamicPenPickError("视觉动态悬停计划未就绪")
    waypoints = plan.get("joint_waypoints", {})
    _confirm(input_fn, "HOVER：路径无遮挡并看守急停？输入 y：")
    arm = None
    try:
        arm = mercury_factory(normalized["device"])
        safe_feedback = _move_dynamic_waypoint(
            arm, waypoints.get("safe_transfer"), normalized, "安全转移点"
        )
        hover_feedback = _move_dynamic_waypoint(
            arm, waypoints.get("hover"), normalized, "目标悬停点"
        )
        result = {
            "result": "passed",
            "command": "hover",
            "plan": plan,
            "safe_feedback": safe_feedback,
            "hover_feedback": hover_feedback,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        result["record_file"] = str(_atomic_json_record(record_dir, "hover", result))
        return result
    except DynamicPenPickError:
        raise
    except Exception as exc:
        raise DynamicPenPickError("动态悬停执行失败：{}".format(exc)) from exc
    finally:
        _stop_best_effort(arm)


def execute_dynamic_grasp(
    plan, grid, mercury_factory, input_fn=input, record_dir=Path("/tmp")
):
    normalized = validate_grid(grid, require_complete=True)
    if not plan.get("grasp_ready"):
        raise DynamicPenPickError("视觉动态抓取计划未就绪")
    waypoints = plan.get("joint_waypoints", {})
    _confirm(input_fn, "GRASP：单笔未移动、路径无遮挡并看守急停？输入 y：")
    arm = None
    try:
        arm = mercury_factory(normalized["device"])
        _safe_feedback(arm)
        _set_gripper(arm, normalized, opened=True)
        safe_feedback = _move_dynamic_waypoint(
            arm, waypoints.get("safe_transfer"), normalized, "安全转移点"
        )
        hover_feedback = _move_dynamic_waypoint(
            arm, waypoints.get("hover"), normalized, "目标高点"
        )
        grasp_feedback = _move_dynamic_waypoint(
            arm, waypoints.get("grasp"), normalized, "目标抓取点"
        )
        _set_gripper(arm, normalized, opened=False)
        _confirm(input_fn, "目视确认已夹住单支笔？输入 y：")
        lift_feedback = _move_dynamic_waypoint(
            arm, waypoints.get("lift"), normalized, "夹持抬升点"
        )
        result = {
            "result": "passed",
            "command": "grasp",
            "plan": plan,
            "safe_feedback": safe_feedback,
            "hover_feedback": hover_feedback,
            "grasp_feedback": grasp_feedback,
            "lift_feedback": lift_feedback,
            "operator_confirmed_grasp": True,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        result["record_file"] = str(_atomic_json_record(record_dir, "grasp", result))
        return result
    except DynamicPenPickError:
        raise
    except Exception as exc:
        raise DynamicPenPickError("动态抓取执行失败：{}".format(exc)) from exc
    finally:
        _stop_best_effort(arm)


def _load_or_initialize_grid(path, arm=None):
    destination = Path(path)
    if destination.is_file():
        grid = load_grid(destination, require_complete=False)
        if arm is not None and grid["arm"] != arm:
            raise DynamicPenPickError(
                "网格属于{}臂，不能按{}臂使用".format(grid["arm"], arm)
            )
        return grid
    selected_arm = arm or "left"
    template_name = (
        "dynamic_pen_grid_right.example.yaml"
        if selected_arm == "right"
        else "dynamic_pen_grid.example.yaml"
    )
    template = Path(__file__).resolve().parents[1] / "config" / template_name
    grid = load_grid(template, require_complete=False)
    atomic_write_grid(destination, grid)
    return grid


def _require_file_argument(value, label):
    if value is None:
        raise DynamicPenPickError("{}命令必须提供{}".format(label, label))
    return value


def _visual_target_from_files(
    snapshot_path,
    handeye_path,
    grid,
    snapshot_max_age_s=None,
):
    shared = _load_shared_module()
    snapshot = _read_json(snapshot_path)
    handeye = _read_yaml(handeye_path)
    try:
        snapshot = _normalize_visual_snapshot(snapshot)
        matrix = _validate_dynamic_handeye(handeye, grid["arm"])
        max_age_s = (
            grid["snapshot_max_age_s"]
            if snapshot_max_age_s is None
            else _positive(snapshot_max_age_s, "snapshot_max_age_s")
        )
        camera_point, _age = shared._validate_snapshot(snapshot, max_age_s, None)
        return _rounded(shared._transform_point(matrix, camera_point))
    except Exception as exc:
        raise _convert_shared_error(exc) from exc


def _print_json(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "init-overlap":
            source = Path(args.grid)
            destination = Path(args.output_grid)
            if source.resolve() == destination.resolve():
                raise DynamicPenPickError("扩展工作网格不能覆盖输入网格")
            if ".completed_" in destination.name:
                raise DynamicPenPickError("扩展工作网格不能使用completed备份文件名")
            if destination.exists():
                raise DynamicPenPickError("扩展工作网格已存在，拒绝覆盖")
            base_grid = load_grid(source, require_complete=True)
            if args.arm is not None and base_grid["arm"] != args.arm:
                raise DynamicPenPickError(
                    "网格属于{}臂，不能按{}臂使用".format(
                        base_grid["arm"], args.arm
                    )
                )
            initialized = initialize_overlap_grid(base_grid)
            atomic_write_grid(destination, initialized)
            _print_json(
                {
                    "result": "initialized",
                    "command": args.command,
                    "arm": initialized["arm"],
                    "input_grid": str(source),
                    "output_grid": str(destination),
                    "nodes": len(_merged_grid_nodes(initialized)),
                    "triangles": len(_grid_triangles(initialized)),
                }
            )
            return 0

        if args.command == "teach-safe":
            grid = _load_or_initialize_grid(args.grid, arm=args.arm)
            if not args.execute:
                _print_json({"result": "dry_run", "command": args.command, "grid": str(args.grid)})
                return 0
            _confirm(input, "确认当前姿态可安全跨区转移并看守急停？输入 y：")
            try:
                from pymycobot import Mercury
            except ImportError as exc:
                raise DynamicPenPickError("缺少pymycobot，无法读取机械臂") from exc
            arm = Mercury(grid["device"])
            try:
                feedback = _safe_feedback(arm)
                updated = record_safe_transfer(grid, feedback, _runtime_joint_limits(arm))
                atomic_write_grid(args.grid, updated)
            finally:
                _stop_best_effort(arm)
            _print_json({"result": "saved", "command": args.command, "grid": str(args.grid)})
            return 0

        if args.command == "teach-node":
            grid = _load_or_initialize_grid(args.grid, arm=args.arm)
            _node_storage_key(grid, args.node)
            if not args.execute:
                _print_json({"result": "dry_run", "command": args.command, "node": args.node, "stage": args.stage})
                return 0
            visual_target = None
            if args.stage == "grasp":
                if args.snapshot is None or args.handeye is None:
                    raise DynamicPenPickError("grasp示教必须提供--snapshot和--handeye")
                visual_target = _visual_target_from_files(
                    args.snapshot,
                    args.handeye,
                    grid,
                    snapshot_max_age_s=args.snapshot_max_age_s,
                )
            _confirm(
                input,
                "确认当前{}臂位置就是{}的{}示教点？输入 y：".format(
                    grid["arm"], args.node, args.stage
                ),
            )
            try:
                from pymycobot import Mercury
            except ImportError as exc:
                raise DynamicPenPickError("缺少pymycobot，无法读取机械臂") from exc
            arm = Mercury(grid["device"])
            try:
                feedback = _safe_feedback(arm)
                updated = record_node_stage(
                    grid,
                    args.node,
                    args.stage,
                    feedback,
                    snapshot_file=args.snapshot,
                    visual_target_arm_m=visual_target,
                )
                atomic_write_grid(args.grid, updated)
            finally:
                _stop_best_effort(arm)
            _print_json({"result": "saved", "command": args.command, "node": args.node, "stage": args.stage, "grid": str(args.grid)})
            return 0

        grid = load_grid(args.grid, require_complete=True)
        if args.command == "validate-grid":
            _print_json(
                {
                    "result": "passed",
                    "nodes": len(_merged_grid_nodes(grid)),
                    "triangles": len(_grid_triangles(grid)),
                }
            )
            return 0
        if args.snapshot is None or args.handeye is None:
            raise DynamicPenPickError("{}必须提供--snapshot和--handeye".format(args.command))
        plan = build_dynamic_plan(_read_json(args.snapshot), _read_yaml(args.handeye), grid)
        if args.command == "plan" or not getattr(args, "execute", False):
            _print_json({"result": "planned", "command": args.command, "plan": plan})
            return 0
        try:
            from pymycobot import Mercury
        except ImportError as exc:
            raise DynamicPenPickError("缺少pymycobot，无法执行机械臂动作") from exc
        if args.command == "hover":
            result = execute_dynamic_hover(plan, grid, Mercury, input, args.record_dir)
        elif args.command == "grasp":
            result = execute_dynamic_grasp(plan, grid, Mercury, input, args.record_dir)
        else:
            raise DynamicPenPickError("未知命令")
        _print_json(result)
        return 0
    except DynamicPenPickError as exc:
        print("[FAIL] {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
