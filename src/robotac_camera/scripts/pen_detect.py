#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""使用已标定的屏幕双目相机识别并测量多支互不重叠的办公笔。"""

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


DEFAULT_CALIBRATION = Path(
    "/home/elephant/robotac_records/task10/stereo/calibration_active.yaml"
)
DEFAULT_RECORD_DIR = Path("/home/elephant/robotac_records/task11/pen_detection")
DEFAULT_DATASET_DIR = Path(
    "/home/elephant/robotac_records/task12/pen_yolo_raw/j12_0"
)
DEFAULT_PREVIEW_FPS = 8.0


class StablePenTracker:
    """仅在同一批三维笔连续若干帧位置一致后发布结果。"""

    def __init__(self, required_frames=3, max_center_shift_m=0.04):
        self.required_frames = max(1, int(required_frames))
        self.max_center_shift_m = float(max_center_shift_m)
        self.previous_centers = None
        self.current_streak = 0

    @staticmethod
    def _centers(pens):
        centers = [
            np.asarray(item["center_camera_m"], dtype=np.float64).reshape(3)
            for item in pens
        ]
        return sorted(centers, key=lambda point: (point[0], point[1], point[2]))

    def update(self, pens):
        current_centers = self._centers(pens)
        if not current_centers:
            self.previous_centers = None
            self.current_streak = 0
            return []
        stable = (
            self.previous_centers is not None
            and len(current_centers) == len(self.previous_centers)
            and all(
                float(np.linalg.norm(current - previous)) <= self.max_center_shift_m
                for current, previous in zip(current_centers, self.previous_centers)
            )
        )
        self.current_streak = self.current_streak + 1 if stable else 1
        self.previous_centers = current_centers
        return list(pens) if self.current_streak >= self.required_frames else []


class PenDetectionError(ValueError):
    """输入、双目几何或运行环境无法产生可靠的笔测量结果。"""


def load_stereo_module():
    """从同一ROS脚本目录加载已经验证过的双目取流和校正实现。"""

    source = Path(__file__).resolve().with_name("stereo_calibrate.py")
    spec = importlib.util.spec_from_file_location(
        "robotac_camera_stereo_runtime", source
    )
    if spec is None or spec.loader is None:
        raise PenDetectionError("无法加载现有双目标定模块")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _normalise_axis_angle(angle_deg: float) -> float:
    angle = float(angle_deg)
    while angle >= 90.0:
        angle -= 180.0
    while angle < -90.0:
        angle += 180.0
    return angle


def _axis_angle_difference(first_deg: float, second_deg: float) -> float:
    difference = abs(_normalise_axis_angle(first_deg - second_deg))
    return min(difference, 180.0 - difference)


def _candidate_from_contour(
    contour: Any,
    image_shape: Sequence[int],
    lab_image: Any,
    cv2_module: Any,
    min_length_px: float,
    max_width_px: float,
    min_aspect_ratio: float,
    min_box_area_px: float,
    max_box_area_ratio: float,
):
    contour_area = float(abs(cv2_module.contourArea(contour)))
    if contour_area <= 0.0:
        return None
    (center_x, center_y), (rect_width, rect_height), raw_angle = (
        cv2_module.minAreaRect(contour)
    )
    if rect_width <= 0.0 or rect_height <= 0.0:
        return None
    length = float(max(rect_width, rect_height))
    width = float(min(rect_width, rect_height))
    box_area = length * width
    image_area = float(int(image_shape[0]) * int(image_shape[1]))
    aspect_ratio = length / max(width, 1e-6)
    if (
        length < float(min_length_px)
        or width > float(max_width_px)
        or aspect_ratio < float(min_aspect_ratio)
        or box_area < float(min_box_area_px)
        or box_area > image_area * float(max_box_area_ratio)
        or contour_area / max(box_area, 1e-6) < 0.18
    ):
        return None

    angle = float(raw_angle)
    if rect_width < rect_height:
        angle += 90.0
    angle = _normalise_axis_angle(angle)
    radians = math.radians(angle)
    axis_x, axis_y = math.cos(radians), math.sin(radians)
    half = length / 2.0
    endpoints = [
        [center_x - half * axis_x, center_y - half * axis_y],
        [center_x + half * axis_x, center_y + half * axis_y],
    ]
    box = np.asarray(
        cv2_module.boxPoints(
            ((float(center_x), float(center_y)), (rect_width, rect_height), raw_angle)
        ),
        dtype=np.float64,
    )
    height, image_width = int(image_shape[0]), int(image_shape[1])
    if (
        float(np.min(box[:, 0])) < 2.0
        or float(np.min(box[:, 1])) < 2.0
        or float(np.max(box[:, 0])) > image_width - 3.0
        or float(np.max(box[:, 1])) > height - 3.0
    ):
        return None
    x, y, bounding_width, bounding_height = cv2_module.boundingRect(
        np.rint(box).astype(np.int32)
    )
    mean_lab = None
    if lab_image is not None:
        colour_mask = np.zeros(image_shape[:2], dtype=np.uint8)
        cv2_module.drawContours(colour_mask, [contour], -1, 255, -1)
        mean_lab = [
            float(value)
            for value in cv2_module.mean(lab_image, mask=colour_mask)[:3]
        ]
    return {
        "center_px": [float(center_x), float(center_y)],
        "length_px": length,
        "width_px": width,
        "aspect_ratio": aspect_ratio,
        "angle_deg": angle,
        "endpoints_px": [[float(v) for v in point] for point in endpoints],
        "box_points": [[float(v) for v in point] for point in box],
        "bounding_box": [int(x), int(y), int(bounding_width), int(bounding_height)],
        "contour_area_px": contour_area,
        "mean_lab": mean_lab,
        "score": float(aspect_ratio * math.sqrt(contour_area)),
    }


def _bounding_iou(first: Mapping[str, Any], second: Mapping[str, Any]) -> float:
    x1, y1, w1, h1 = first["bounding_box"]
    x2, y2, w2, h2 = second["bounding_box"]
    left, top = max(x1, x2), max(y1, y2)
    right, bottom = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = w1 * h1 + w2 * h2 - intersection
    return float(intersection) / float(union) if union > 0 else 0.0


def _collinear_fragments(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """判断两个短轮廓是否属于同一支笔的相邻同轴片段。"""

    if _axis_angle_difference(first["angle_deg"], second["angle_deg"]) > 15.0:
        return False
    first_angle = math.radians(_normalise_axis_angle(first["angle_deg"]))
    second_angle = math.radians(_normalise_axis_angle(second["angle_deg"]))
    first_axis = np.array([math.cos(first_angle), math.sin(first_angle)])
    second_axis = np.array([math.cos(second_angle), math.sin(second_angle)])
    if float(np.dot(first_axis, second_axis)) < 0.0:
        second_axis = -second_axis
    axis = first_axis + second_axis
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 1e-9:
        return False
    axis /= axis_norm
    delta = np.asarray(second["center_px"], dtype=np.float64) - np.asarray(
        first["center_px"], dtype=np.float64
    )
    parallel_distance = abs(float(np.dot(delta, axis)))
    perpendicular_distance = abs(float(axis[0] * delta[1] - axis[1] * delta[0]))
    along_axis_gap = parallel_distance - 0.5 * (
        float(first["length_px"]) + float(second["length_px"])
    )
    return perpendicular_distance <= 18.0 and along_axis_gap <= 25.0


def _fragment_group_is_coherent(
    indices: Sequence[int], candidates: Sequence[Mapping[str, Any]]
) -> bool:
    """验证整个碎片组只有一条统一轴线，避免成对条件发生链式扩张。"""

    group = [candidates[index] for index in indices]
    for first_index, first in enumerate(group):
        for second in group[first_index + 1 :]:
            if _axis_angle_difference(first["angle_deg"], second["angle_deg"]) > 15.0:
                return False

    reference_angle = math.radians(_normalise_axis_angle(group[0]["angle_deg"]))
    reference_axis = np.array([math.cos(reference_angle), math.sin(reference_angle)])
    weighted_axis = np.zeros(2, dtype=np.float64)
    for candidate in group:
        angle = math.radians(_normalise_axis_angle(candidate["angle_deg"]))
        axis = np.array([math.cos(angle), math.sin(angle)])
        if float(np.dot(axis, reference_axis)) < 0.0:
            axis = -axis
        weighted_axis += axis * float(candidate["length_px"])
    axis_norm = float(np.linalg.norm(weighted_axis))
    if axis_norm <= 1e-9:
        return False
    axis = weighted_axis / axis_norm
    normal = np.array([-axis[1], axis[0]])
    intervals = []
    perpendicular_positions = []
    for candidate in group:
        center = np.asarray(candidate["center_px"], dtype=np.float64)
        projection = float(np.dot(center, axis))
        half_length = 0.5 * float(candidate["length_px"])
        intervals.append(
            (
                projection - half_length,
                projection + half_length,
                bool(candidate.get("is_full_candidate", False)),
            )
        )
        perpendicular_positions.append(float(np.dot(center, normal)))
    if max(perpendicular_positions) - min(perpendicular_positions) > 18.0:
        return False
    intervals.sort(key=lambda item: item[0])
    running_end = intervals[0][1]
    for start, end, _is_full in intervals[1:]:
        if start - running_end > 25.0:
            return False
        running_end = max(running_end, end)
    full_intervals = [item for item in intervals if item[2]]
    if len(full_intervals) > 1:
        return False
    return True


def _merge_candidate_fragments(
    candidates: Sequence[Mapping[str, Any]],
    image_shape: Sequence[int],
    lab_image: Any,
    cv2_module: Any,
    min_length_px: float,
    max_width_px: float,
    min_aspect_ratio: float,
    min_box_area_px: float,
    max_box_area_ratio: float,
) -> list:
    """把方向相近且沿同一直线相邻的短轮廓合成完整笔候选。"""

    components = [[index] for index in range(len(candidates))]
    changed = True
    while changed:
        changed = False
        for first_group_index in range(len(components)):
            if changed:
                break
            for second_group_index in range(first_group_index + 1, len(components)):
                first_group = components[first_group_index]
                second_group = components[second_group_index]
                connected = any(
                    _collinear_fragments(candidates[first], candidates[second])
                    for first in first_group
                    for second in second_group
                )
                proposed = first_group + second_group
                if not connected or not _fragment_group_is_coherent(proposed, candidates):
                    continue
                components[first_group_index] = proposed
                components.pop(second_group_index)
                changed = True
                break

    merged = []
    for component in components:
        points = np.concatenate(
            [
                np.asarray(candidates[index]["box_points"], dtype=np.float32).reshape(-1, 2)
                for index in component
            ],
            axis=0,
        )
        hull = np.rint(
            cv2_module.convexHull(points.reshape(-1, 1, 2))
        ).astype(np.int32)
        candidate = _candidate_from_contour(
            hull,
            image_shape,
            lab_image,
            cv2_module,
            min_length_px,
            max_width_px,
            min_aspect_ratio,
            min_box_area_px,
            max_box_area_ratio,
        )
        if candidate is not None:
            merged.append(candidate)
    return merged


def _min_cost_max_assignment(
    left_ids: Sequence[int],
    right_ids: Sequence[int],
    proposal_by_pair: Mapping[Any, Any],
    forbidden_pair=None,
):
    """用单位容量最小费用最大流求最大匹配，候选数量不设人为上限。"""

    left_ids = tuple(left_ids)
    right_ids = tuple(right_ids)
    source = 0
    left_offset = 1
    right_offset = left_offset + len(left_ids)
    sink = right_offset + len(right_ids)
    graph = [[] for _ in range(sink + 1)]
    proposal_edges = {}

    def add_edge(start, end, capacity, cost):
        forward = [end, len(graph[end]), capacity, float(cost)]
        backward = [start, len(graph[start]), 0, -float(cost)]
        graph[start].append(forward)
        graph[end].append(backward)
        return forward

    for left_position in range(len(left_ids)):
        add_edge(source, left_offset + left_position, 1, 0.0)
    for right_position in range(len(right_ids)):
        add_edge(right_offset + right_position, sink, 1, 0.0)
    for left_position, left_id in enumerate(left_ids):
        for right_position, right_id in enumerate(right_ids):
            pair = (left_id, right_id)
            if pair == forbidden_pair:
                continue
            proposal = proposal_by_pair.get(pair)
            if proposal is None:
                continue
            proposal_edges[pair] = add_edge(
                left_offset + left_position,
                right_offset + right_position,
                1,
                float(proposal[0]),
            )

    flow = 0
    total_cost = 0.0
    node_count = len(graph)
    while True:
        distances = [float("inf")] * node_count
        previous = [None] * node_count
        in_queue = [False] * node_count
        queue = [source]
        distances[source] = 0.0
        in_queue[source] = True
        queue_start = 0
        while queue_start < len(queue):
            node = queue[queue_start]
            queue_start += 1
            in_queue[node] = False
            for edge_index, edge in enumerate(graph[node]):
                neighbour, _, capacity, cost = edge
                candidate_distance = distances[node] + cost
                if capacity <= 0 or candidate_distance >= distances[neighbour] - 1e-12:
                    continue
                distances[neighbour] = candidate_distance
                previous[neighbour] = (node, edge_index)
                if not in_queue[neighbour]:
                    queue.append(neighbour)
                    in_queue[neighbour] = True
        if previous[sink] is None:
            break
        node = sink
        while node != source:
            parent, edge_index = previous[node]
            edge = graph[parent][edge_index]
            edge[2] -= 1
            graph[node][edge[1]][2] += 1
            node = parent
        flow += 1
        total_cost += distances[sink]

    selected_pairs = tuple(
        pair for pair, edge in proposal_edges.items() if edge[2] == 0
    )
    selected_pairs = tuple(sorted(selected_pairs, key=lambda pair: pair[0]))
    return flow, float(total_cost), selected_pairs


def _best_unordered_assignment(
    left_ids: Sequence[int],
    right_ids: Sequence[int],
    proposal_by_pair: Mapping[Any, Any],
    min_assignment_margin: float,
):
    """按候选自身代价做全局分配，不使用目标顺序或跨目标深度先验。"""

    if not left_ids or not right_ids:
        return None
    best_count, best_cost, best_pairs = _min_cost_max_assignment(
        left_ids, right_ids, proposal_by_pair
    )
    if best_count == 0:
        return None

    # 任一不同的同基数匹配都至少缺少最佳匹配中的一条边。逐条禁用这些边，
    # 所得最小代价就是全局第二优解，用它判断左右配对是否存在歧义。
    second_cost = None
    for pair in best_pairs:
        alternative_count, alternative_cost, _ = _min_cost_max_assignment(
            left_ids,
            right_ids,
            proposal_by_pair,
            forbidden_pair=pair,
        )
        if alternative_count != best_count:
            continue
        if second_cost is None or alternative_cost < second_cost:
            second_cost = alternative_cost
    margin = None if second_cost is None else float(second_cost - best_cost)
    if margin is not None and margin < float(min_assignment_margin):
        return None
    return best_pairs, margin


def detect_pen_candidates(
    frame: Any,
    cv2_module: Any = None,
    min_length_px: float = 45.0,
    max_width_px: float = 45.0,
    min_aspect_ratio: float = 3.0,
    min_box_area_px: float = 250.0,
    max_box_area_ratio: float = 0.18,
    roi_top_ratio: float = 0.15,
    roi_bottom_ratio: float = 0.85,
) -> list:
    """由灰度、边缘和细长轮廓检测一幅画面中的所有分离办公笔。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover - robot image supplies OpenCV.
            raise PenDetectionError("缺少OpenCV，无法识别办公笔") from exc
    image = np.asarray(frame)
    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2_module.cvtColor(image, cv2_module.COLOR_BGR2GRAY)
        lab_image = cv2_module.cvtColor(image, cv2_module.COLOR_BGR2LAB)
    elif image.ndim == 2:
        gray = image.astype(np.uint8, copy=False)
        lab_image = None
    else:
        raise PenDetectionError("识别画面必须为灰度或BGR图像")
    if gray.shape[0] < 20 or gray.shape[1] < 20:
        raise PenDetectionError("识别画面尺寸过小")
    roi_top = float(gray.shape[0]) * float(roi_top_ratio)
    roi_bottom = float(gray.shape[0]) * float(roi_bottom_ratio)
    if not 0.0 <= roi_top_ratio < roi_bottom_ratio <= 1.0:
        raise PenDetectionError("桌面识别区域比例必须满足0<=top<bottom<=1")
    blurred = cv2_module.GaussianBlur(gray, (5, 5), 0)
    _threshold, binary = cv2_module.threshold(
        blurred, 0, 255, cv2_module.THRESH_BINARY + cv2_module.THRESH_OTSU
    )
    inverted = cv2_module.bitwise_not(binary)
    edges = cv2_module.Canny(blurred, 40, 120)
    close_kernel = cv2_module.getStructuringElement(cv2_module.MORPH_ELLIPSE, (5, 5))
    open_kernel = cv2_module.getStructuringElement(cv2_module.MORPH_ELLIPSE, (3, 3))
    masks = []
    for source in (binary, inverted, edges):
        closed = cv2_module.morphologyEx(source, cv2_module.MORPH_CLOSE, close_kernel)
        cleaned = cv2_module.morphologyEx(closed, cv2_module.MORPH_OPEN, open_kernel)
        masks.append(cleaned)

    raw_candidates = []
    for mask in masks:
        contours, _hierarchy = cv2_module.findContours(
            mask, cv2_module.RETR_EXTERNAL, cv2_module.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            candidate = _candidate_from_contour(
                contour,
                gray.shape,
                lab_image,
                cv2_module,
                min(float(min_length_px), 20.0),
                max(float(max_width_px), 60.0),
                min(float(min_aspect_ratio), 2.0),
                min(float(min_box_area_px), 50.0),
                max_box_area_ratio,
            )
            if candidate is not None:
                candidate_box_area = (
                    float(candidate["length_px"]) * float(candidate["width_px"])
                )
                candidate["is_full_candidate"] = bool(
                    float(candidate["length_px"]) >= max(float(min_length_px), 75.0)
                    and float(candidate["width_px"]) <= float(max_width_px)
                    and float(candidate["aspect_ratio"]) >= float(min_aspect_ratio)
                    and candidate_box_area >= float(min_box_area_px)
                    and candidate_box_area
                    <= float(gray.shape[0] * gray.shape[1]) * float(max_box_area_ratio)
                )
            if (
                candidate is not None
                and roi_top <= candidate["center_px"][1] <= roi_bottom
            ):
                raw_candidates.append(candidate)

    deduplicated = []
    for candidate in sorted(raw_candidates, key=lambda item: item["score"], reverse=True):
        if any(_bounding_iou(candidate, previous) >= 0.45 for previous in deduplicated):
            continue
        deduplicated.append(candidate)
    merged = _merge_candidate_fragments(
        deduplicated,
        gray.shape,
        lab_image,
        cv2_module,
        min_length_px,
        max_width_px,
        min_aspect_ratio,
        min_box_area_px,
        max_box_area_ratio,
    )
    accepted = []
    for candidate in sorted(merged, key=lambda item: item["score"], reverse=True):
        if any(_bounding_iou(candidate, previous) >= 0.45 for previous in accepted):
            continue
        accepted.append(candidate)
    accepted.sort(key=lambda item: (item["center_px"][0], item["center_px"][1]))
    return accepted


def match_pen_candidates(
    left_candidates: Sequence[Mapping[str, Any]],
    right_candidates: Sequence[Mapping[str, Any]],
    max_y_diff_px: float = 8.0,
    max_angle_diff_deg: float = 20.0,
    max_length_relative_diff: float = 0.35,
    max_width_relative_diff: float = 0.55,
    min_disparity_px: float = 1.0,
    max_disparity_px: float = 400.0,
    min_assignment_margin: float = 0.05,
    max_lab_distance: float = 60.0,
) -> list:
    """按极线、形状和视差一致性全局分配；歧义组不输出测量。"""

    proposals = []
    for left_index, left in enumerate(left_candidates):
        for right_index, right in enumerate(right_candidates):
            left_x, left_y = [float(value) for value in left["center_px"]]
            right_x, right_y = [float(value) for value in right["center_px"]]
            y_difference = abs(left_y - right_y)
            disparity = left_x - right_x
            angle_difference = _axis_angle_difference(
                float(left["angle_deg"]), float(right["angle_deg"])
            )
            left_length, right_length = float(left["length_px"]), float(right["length_px"])
            left_width, right_width = float(left["width_px"]), float(right["width_px"])
            length_relative = abs(left_length - right_length) / max(left_length, right_length)
            width_relative = abs(left_width - right_width) / max(left_width, right_width)
            left_lab = left.get("mean_lab")
            right_lab = right.get("mean_lab")
            lab_distance = 0.0
            if left_lab is not None and right_lab is not None:
                lab_distance = float(
                    np.linalg.norm(
                        np.asarray(left_lab, dtype=np.float64)
                        - np.asarray(right_lab, dtype=np.float64)
                    )
                )
            if (
                y_difference > float(max_y_diff_px)
                or angle_difference > float(max_angle_diff_deg)
                or length_relative > float(max_length_relative_diff)
                or width_relative > float(max_width_relative_diff)
                or disparity < float(min_disparity_px)
                or disparity > float(max_disparity_px)
                or lab_distance > float(max_lab_distance)
            ):
                continue
            cost = (
                y_difference / max(float(max_y_diff_px), 1e-6)
                + angle_difference / max(float(max_angle_diff_deg), 1e-6)
                + length_relative
                + 0.5 * width_relative
                + lab_distance / max(float(max_lab_distance), 1e-6)
            )
            proposals.append((cost, left_index, right_index, disparity, y_difference))

    proposal_by_pair = {
        (left_index, right_index): (cost, disparity, y_difference)
        for cost, left_index, right_index, disparity, y_difference in proposals
    }
    adjacency = {}
    for _cost, left_index, right_index, _disparity, _y_difference in proposals:
        left_node, right_node = ("L", left_index), ("R", right_index)
        adjacency.setdefault(left_node, set()).add(right_node)
        adjacency.setdefault(right_node, set()).add(left_node)
    components = []
    remaining_nodes = set(adjacency)
    while remaining_nodes:
        pending = [remaining_nodes.pop()]
        component = set()
        while pending:
            node = pending.pop()
            if node in component:
                continue
            component.add(node)
            for neighbour in adjacency.get(node, ()):
                if neighbour not in component:
                    remaining_nodes.discard(neighbour)
                    pending.append(neighbour)
        components.append(component)

    matches = []
    for component in components:
        left_ids = sorted(index for side, index in component if side == "L")
        right_ids = sorted(index for side, index in component if side == "R")
        assignment = _best_unordered_assignment(
            left_ids,
            right_ids,
            proposal_by_pair,
            min_assignment_margin,
        )
        if assignment is None:
            continue
        selected_pairs, assignment_margin = assignment
        for left_index, right_index in selected_pairs:
            cost, disparity, y_difference = proposal_by_pair[(left_index, right_index)]
            matches.append(
                {
                    "left_index": int(left_index),
                    "right_index": int(right_index),
                    "cost": float(cost),
                    "disparity_px": float(disparity),
                    "epipolar_error_px": float(y_difference),
                    "assignment_margin": assignment_margin,
                }
            )
    matches.sort(key=lambda item: item["left_index"])
    return matches


def triangulate_points_3d(
    left_points: Any,
    right_points: Any,
    calibration: Mapping[str, Any],
    cv2_module: Any = None,
) -> np.ndarray:
    """使用校正投影矩阵把对应像素点转换到左相机三维坐标系。"""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover
            raise PenDetectionError("缺少OpenCV，无法进行三角测量") from exc
    try:
        left = np.asarray(left_points, dtype=np.float64).reshape(-1, 2)
        right = np.asarray(right_points, dtype=np.float64).reshape(-1, 2)
        projection_left = np.asarray(calibration["P1"], dtype=np.float64).reshape(3, 4)
        projection_right = np.asarray(calibration["P2"], dtype=np.float64).reshape(3, 4)
    except (KeyError, TypeError, ValueError) as exc:
        raise PenDetectionError("双目投影矩阵或对应像素点格式无效") from exc
    if left.shape != right.shape or len(left) == 0:
        raise PenDetectionError("左右对应像素点数量不一致或为空")
    homogeneous = cv2_module.triangulatePoints(
        projection_left, projection_right, left.T, right.T
    )
    scale = np.asarray(homogeneous[3], dtype=np.float64)
    if np.any(np.abs(scale) < 1e-9):
        raise PenDetectionError("三角测量出现无穷远点")
    points = (np.asarray(homogeneous[:3], dtype=np.float64) / scale).T
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0.0):
        raise PenDetectionError("三角测量产生无效或位于相机后方的坐标")
    return points


def rectified_to_left_camera_points(
    rectified_points: Any,
    calibration: Mapping[str, Any],
) -> np.ndarray:
    """以R1的逆旋转把校正坐标转换回原始screen_left光学坐标。"""

    try:
        points = np.asarray(rectified_points, dtype=np.float64).reshape(-1, 3)
        rotation = np.asarray(calibration["R1"], dtype=np.float64).reshape(3, 3)
    except (KeyError, TypeError, ValueError) as exc:
        raise PenDetectionError("标定文件缺少有效的左相机校正旋转R1") from exc
    converted = (rotation.T @ points.T).T
    if not np.isfinite(converted).all():
        raise PenDetectionError("左相机坐标转换产生无效数值")
    return converted


def _aligned_right_endpoints(
    left_endpoints: Sequence[Sequence[float]],
    right_endpoints: Sequence[Sequence[float]],
) -> list:
    direct = sum(
        abs(float(left_endpoints[index][1]) - float(right_endpoints[index][1]))
        for index in (0, 1)
    )
    reversed_cost = sum(
        abs(float(left_endpoints[index][1]) - float(right_endpoints[1 - index][1]))
        for index in (0, 1)
    )
    selected = right_endpoints if direct <= reversed_cost else list(reversed(right_endpoints))
    return [[float(value) for value in point] for point in selected]


def analyse_rectified_pair(
    left_frame: Any,
    right_frame: Any,
    calibration: Mapping[str, Any],
    cv2_module: Any = None,
    detector_kwargs: Mapping[str, Any] = None,
    matcher_kwargs: Mapping[str, Any] = None,
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.20,
    min_pen_length_m: float = 0.08,
    max_pen_length_m: float = 0.22,
) -> dict:
    """检测、匹配并测量一组已经校正的双目画面。"""

    detector_options = {} if detector_kwargs is None else dict(detector_kwargs)
    left_candidates = detect_pen_candidates(left_frame, cv2_module=cv2_module, **detector_options)
    right_candidates = detect_pen_candidates(right_frame, cv2_module=cv2_module, **detector_options)
    return analyse_candidate_pair(
        left_candidates,
        right_candidates,
        calibration,
        cv2_module=cv2_module,
        matcher_kwargs=matcher_kwargs,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        min_pen_length_m=min_pen_length_m,
        max_pen_length_m=max_pen_length_m,
    )


def analyse_candidate_pair(
    left_candidates: Sequence[Mapping[str, Any]],
    right_candidates: Sequence[Mapping[str, Any]],
    calibration: Mapping[str, Any],
    cv2_module: Any = None,
    matcher_kwargs: Mapping[str, Any] = None,
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.20,
    min_pen_length_m: float = 0.08,
    max_pen_length_m: float = 0.22,
) -> dict:
    """把任意检测器给出的左右笔候选匹配并转换成三维结果。"""

    matcher_options = {} if matcher_kwargs is None else dict(matcher_kwargs)
    matches = match_pen_candidates(left_candidates, right_candidates, **matcher_options)
    pens = []
    rejected = []
    for match in matches:
        left = left_candidates[match["left_index"]]
        right = right_candidates[match["right_index"]]
        try:
            rectified_center = triangulate_points_3d(
                [left["center_px"]], [right["center_px"]], calibration, cv2_module
            )[0]
            right_endpoints = _aligned_right_endpoints(
                left["endpoints_px"], right["endpoints_px"]
            )
            rectified_endpoints = triangulate_points_3d(
                left["endpoints_px"], right_endpoints, calibration, cv2_module
            )
            center_from_pixels = rectified_to_left_camera_points(
                [rectified_center], calibration
            )[0]
            endpoints = rectified_to_left_camera_points(
                rectified_endpoints, calibration
            )
            center = np.mean(endpoints, axis=0)
            axis = endpoints[1] - endpoints[0]
            measured_length = float(np.linalg.norm(axis))
            if not float(min_depth_m) <= float(center[2]) <= float(max_depth_m):
                raise PenDetectionError("三维中心超出桌面工作距离")
            if not float(min_pen_length_m) <= measured_length <= float(max_pen_length_m):
                raise PenDetectionError("三维长度超出办公笔合理范围")
            axis_unit = axis / measured_length
            center_consistency_error = float(np.linalg.norm(center_from_pixels - center))
            if center_consistency_error > max(0.04, 0.35 * measured_length):
                raise PenDetectionError("独立中心与三维端点中点不一致")
        except PenDetectionError as exc:
            rejected.append(
                {
                    "left_index": match["left_index"],
                    "right_index": match["right_index"],
                    "reason": str(exc),
                }
            )
            continue
        pens.append(
            {
                "id": 0,
                "left_index": match["left_index"],
                "right_index": match["right_index"],
                "left_center_px": [float(value) for value in left["center_px"]],
                "right_center_px": [float(value) for value in right["center_px"]],
                "left_box_points": left["box_points"],
                "right_box_points": right["box_points"],
                "image_angle_deg": float(left["angle_deg"]),
                "center_camera_m": [float(value) for value in center],
                "grasp_center_camera_m": [float(value) for value in center],
                "independent_center_camera_m": [
                    float(value) for value in center_from_pixels
                ],
                "center_rectified_left_m": [
                    float(value) for value in rectified_center
                ],
                "endpoints_camera_m": [
                    [float(value) for value in point] for point in endpoints
                ],
                "center_consistency_error_m": center_consistency_error,
                "axis_camera_unit": [float(value) for value in axis_unit],
                "length_m": measured_length,
                "disparity_px": float(match["disparity_px"]),
                "epipolar_error_px": float(match["epipolar_error_px"]),
                "confidence": min(
                    float(left.get("confidence", left.get("score", 1.0))),
                    float(right.get("confidence", right.get("score", 1.0))),
                ),
            }
        )
    pens.sort(key=lambda item: (item["left_center_px"][0], item["left_center_px"][1]))
    for identifier, item in enumerate(pens, start=1):
        item["id"] = identifier
    return {
        "coordinate_frame": "screen_left_optical_frame",
        "coordinate_convention": "原始screen_left光学坐标：X向右，Y向下，Z向前，单位米",
        "left_candidate_count": len(left_candidates),
        "right_candidate_count": len(right_candidates),
        "matched_pair_count": len(matches),
        "left_candidates": left_candidates,
        "right_candidates": right_candidates,
        "pens": pens,
        "rejected_matches": rejected,
    }


def build_detection_preview(
    left_frame: Any,
    right_frame: Any,
    analysis: Mapping[str, Any],
    cv2_module: Any = None,
) -> np.ndarray:
    """绘制候选轮廓、匹配编号和左相机坐标系三维结果。"""

    if cv2_module is None:
        import cv2 as cv2_module
    left = np.ascontiguousarray(np.asarray(left_frame).copy())
    right = np.ascontiguousarray(np.asarray(right_frame).copy())
    if left.ndim != 3 or right.ndim != 3 or left.shape != right.shape:
        raise PenDetectionError("左右预览画面尺寸不一致")
    for panel in (left, right):
        for y in range(80, panel.shape[0], 80):
            cv2_module.line(panel, (0, y), (panel.shape[1] - 1, y), (60, 60, 60), 1)

    matched_left = {item["left_index"] for item in analysis["pens"]}
    matched_right = {item["right_index"] for item in analysis["pens"]}
    for side, panel, candidates, matched in (
        ("L", left, analysis["left_candidates"], matched_left),
        ("R", right, analysis["right_candidates"], matched_right),
    ):
        for index, candidate in enumerate(candidates):
            colour = (0, 190, 255) if index not in matched else (0, 255, 0)
            box = np.rint(np.asarray(candidate["box_points"])).astype(np.int32)
            cv2_module.polylines(panel, [box], True, colour, 2, cv2_module.LINE_AA)
            center = tuple(np.rint(candidate["center_px"]).astype(int))
            cv2_module.circle(panel, center, 4, colour, -1)
            if index not in matched:
                cv2_module.putText(
                    panel, side + "?", (center[0] + 6, center[1] - 6),
                    cv2_module.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2_module.LINE_AA,
                )
    for item in analysis["pens"]:
        position = item["center_camera_m"]
        label = "P{} X{:.2f} Y{:.2f} Z{:.2f}m".format(
            item["id"], position[0], position[1], position[2]
        )
        for panel, center_key in ((left, "left_center_px"), (right, "right_center_px")):
            center = tuple(np.rint(item[center_key]).astype(int))
            cv2_module.putText(
                panel, label, (max(4, center[0] - 55), max(18, center[1] - 12)),
                cv2_module.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1,
                cv2_module.LINE_AA,
            )
    for panel, title in ((left, "LEFT sensor0"), (right, "RIGHT sensor1")):
        cv2_module.rectangle(panel, (0, 0), (panel.shape[1] - 1, 34), (0, 0, 0), -1)
        cv2_module.putText(
            panel, title, (8, 24), cv2_module.FONT_HERSHEY_SIMPLEX, 0.65,
            (255, 255, 255), 2, cv2_module.LINE_AA,
        )
    preview = np.hstack((left, right))
    footer = "PENS={} | STABLE={}/3 | S save | Q quit | XYZ screen_left".format(
        len(analysis["pens"]), min(int(analysis.get("stability_frames", 0)), 3)
    )
    cv2_module.rectangle(
        preview, (0, preview.shape[0] - 34),
        (preview.shape[1] - 1, preview.shape[0] - 1), (0, 0, 0), -1,
    )
    cv2_module.putText(
        preview, footer, (8, preview.shape[0] - 10),
        cv2_module.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 0), 2,
        cv2_module.LINE_AA,
    )
    return np.ascontiguousarray(preview)


def _write_image_atomic(path: Path, image: np.ndarray, cv2_module: Any) -> None:
    temporary = path.with_name(".{}.{}.tmp{}".format(path.stem, os.getpid(), path.suffix))
    try:
        if not cv2_module.imwrite(str(temporary), image):
            raise PenDetectionError("无法保存图像{}".format(path))
        temporary.replace(path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def save_detection_record(
    record_dir: Path,
    left_frame: Any,
    right_frame: Any,
    preview: Any,
    analysis: Mapping[str, Any],
    now_text: str = None,
    cv2_module: Any = None,
) -> dict:
    """保存一次原始双目画面、标注预览和可供机械臂阶段读取的JSON。"""

    if cv2_module is None:
        import cv2 as cv2_module
    directory = Path(record_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = now_text or datetime.now().strftime("%Y%m%dT%H%M%S%f")
    names = {
        "left_image": "pen_{}_left.png".format(stamp),
        "right_image": "pen_{}_right.png".format(stamp),
        "preview_image": "pen_{}_preview.jpg".format(stamp),
        "json_record": "pen_{}.json".format(stamp),
    }
    _write_image_atomic(directory / names["left_image"], np.asarray(left_frame), cv2_module)
    _write_image_atomic(directory / names["right_image"], np.asarray(right_frame), cv2_module)
    _write_image_atomic(directory / names["preview_image"], np.asarray(preview), cv2_module)
    payload = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="milliseconds"),
        "coordinate_frame": analysis.get(
            "coordinate_frame", "screen_left_optical_frame"
        ),
        "coordinate_convention": analysis.get(
            "coordinate_convention",
            "原始screen_left光学坐标：X向右，Y向下，Z向前，单位米",
        ),
        "pen_count": len(analysis.get("pens", [])),
        "pens": analysis.get("pens", []),
        "left_candidate_count": analysis.get("left_candidate_count", 0),
        "right_candidate_count": analysis.get("right_candidate_count", 0),
        "matched_pair_count": analysis.get("matched_pair_count", 0),
        "raw_pen_count": analysis.get("raw_pen_count", len(analysis.get("pens", []))),
        "stability_frames": analysis.get("stability_frames", 0),
        "left_image": names["left_image"],
        "right_image": names["right_image"],
        "preview_image": names["preview_image"],
    }
    destination = directory / names["json_record"]
    temporary = destination.with_name(".{}.{}.tmp.json".format(destination.stem, os.getpid()))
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
    return names


def save_dataset_pair(
    record_dir: Path,
    left_frame: Any,
    right_frame: Any,
    now_text: str = None,
    cv2_module: Any = None,
) -> dict:
    """只保存一组可供YOLO标注的左右校正PNG。"""

    if cv2_module is None:
        import cv2 as cv2_module
    directory = Path(record_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = now_text or datetime.now().strftime("%Y%m%dT%H%M%S%f")
    names = {
        "left_image": "pen_{}_left.png".format(stamp),
        "right_image": "pen_{}_right.png".format(stamp),
    }
    _write_image_atomic(
        directory / names["left_image"], np.asarray(left_frame), cv2_module
    )
    _write_image_atomic(
        directory / names["right_image"], np.asarray(right_frame), cv2_module
    )
    return names


def run_dataset_capture(
    args: Any, stereo_module: Any = None, cv2_module: Any = None
) -> int:
    """实时显示校正双目画面，按S时仅保存左右PNG。"""

    stereo = load_stereo_module() if stereo_module is None else stereo_module
    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover
            raise PenDetectionError("缺少OpenCV，无法显示数据集采集预览") from exc
    calibration_path = Path(args.calibration)
    calibration = stereo.load_calibration(calibration_path)
    width = int(calibration["image_width"])
    height = int(calibration["image_height"])
    frame_interval = 1.0 / max(float(args.fps), 1.0)
    capture = stereo.PersistentArgusPair(width=width, height=height)
    print("===== ROBOTAC办公笔YOLO双目数据集采集 =====")
    print("标定文件：{}".format(calibration_path))
    print("左画面=screen_left sensor0；右画面=screen_right sensor1")
    print("机器人屏幕按s保存，按q退出；SSH终端输入s或q后按Enter。")
    print("只保存左右校正PNG，不运行识别，不生成JSON或预览图。")
    try:
        capture.start()
        while True:
            started = time.monotonic()
            left_raw, right_raw = capture.read_pair()
            left, right = stereo.rectify_pair(
                left_raw, right_raw, calibration, cv2_module
            )
            preview = np.hstack((left, right))
            try:
                cv2_module.imshow("ROBOTAC YOLO stereo dataset capture", preview)
                window_key = int(cv2_module.waitKey(1)) & 0xFF
            except Exception as exc:
                raise PenDetectionError(
                    "无法在机器人屏幕显示预览，请使用DISPLAY=:0：{}".format(exc)
                ) from exc
            terminal_key = stereo.poll_terminal_key()
            key = terminal_key if terminal_key >= 0 else window_key
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                names = save_dataset_pair(
                    Path(args.record_dir), left, right, cv2_module=cv2_module
                )
                print(
                    "[PASS] 已保存双目图：{}、{}".format(
                        Path(args.record_dir) / names["left_image"],
                        Path(args.record_dir) / names["right_image"],
                    )
                )
            remaining = frame_interval - (time.monotonic() - started)
            if remaining > 0.0:
                time.sleep(remaining)
    finally:
        try:
            capture.close()
        finally:
            try:
                cv2_module.destroyAllWindows()
            except Exception:
                pass
    print("[PASS] YOLO双目数据集采集已正常结束")
    return 0


def run_preview(args: Any, stereo_module: Any = None, cv2_module: Any = None) -> int:
    """持续显示识别结果；仅在按S时保存，不控制机器人运动。"""

    stereo = load_stereo_module() if stereo_module is None else stereo_module
    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:  # pragma: no cover
            raise PenDetectionError("缺少OpenCV，无法显示识别预览") from exc
    calibration_path = Path(args.calibration)
    calibration = stereo.load_calibration(calibration_path)
    width = int(calibration["image_width"])
    height = int(calibration["image_height"])
    detector_kwargs = {
        "min_length_px": float(args.min_length_px),
        "max_width_px": float(args.max_width_px),
        "min_aspect_ratio": float(args.min_aspect_ratio),
        "min_box_area_px": float(args.min_box_area_px),
        "roi_top_ratio": float(args.roi_top_ratio),
        "roi_bottom_ratio": float(args.roi_bottom_ratio),
    }
    frame_interval = 1.0 / max(float(args.fps), 1.0)
    capture = stereo.PersistentArgusPair(width=width, height=height)
    stability = StablePenTracker(required_frames=3, max_center_shift_m=0.04)
    print("===== ROBOTAC多支办公笔双目轮廓识别 =====")
    print("标定文件：{}".format(calibration_path))
    print("坐标：原始screen_left光学坐标X向右、Y向下、Z向前，单位米")
    print("机器人屏幕按s保存，按q退出；SSH终端输入s或q后按Enter。")
    print("本程序只识别和测距，不控制机械臂、夹爪或底盘。")
    last_status = 0.0
    try:
        capture.start()
        while True:
            started = time.monotonic()
            left_raw, right_raw = capture.read_pair()
            left, right = stereo.rectify_pair(
                left_raw, right_raw, calibration, cv2_module
            )
            analysis = analyse_rectified_pair(
                left, right, calibration, cv2_module,
                detector_kwargs=detector_kwargs,
                min_depth_m=float(args.min_depth_m),
                max_depth_m=float(args.max_depth_m),
                min_pen_length_m=float(args.min_pen_length_m),
                max_pen_length_m=float(args.max_pen_length_m),
            )
            raw_pen_count = len(analysis["pens"])
            analysis["pens"] = stability.update(analysis["pens"])
            analysis["raw_pen_count"] = raw_pen_count
            analysis["stability_frames"] = stability.current_streak
            preview = build_detection_preview(left, right, analysis, cv2_module)
            try:
                cv2_module.imshow("ROBOTAC stereo pen detection", preview)
                window_key = int(cv2_module.waitKey(1)) & 0xFF
            except Exception as exc:
                raise PenDetectionError(
                    "无法在机器人屏幕显示预览，请使用DISPLAY=:0：{}".format(exc)
                ) from exc
            terminal_key = stereo.poll_terminal_key()
            key = terminal_key if terminal_key >= 0 else window_key
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                names = save_detection_record(
                    Path(args.record_dir), left, right, preview, analysis,
                    cv2_module=cv2_module,
                )
                print(
                    "[PASS] 已保存：{}；识别到{}支笔".format(
                        Path(args.record_dir) / names["json_record"],
                        len(analysis["pens"]),
                    )
                )
                for item in analysis["pens"]:
                    x, y, z = item["center_camera_m"]
                    print(
                        "  P{}：X={:.3f} m，Y={:.3f} m，Z={:.3f} m，图像角度={:.1f}°".format(
                            item["id"], x, y, z, item["image_angle_deg"]
                        )
                    )
            now = time.monotonic()
            if now - last_status >= 2.0:
                print(
                    "[INFO] 左候选={}，右候选={}，三维候选={}，稳定有效={}（{}/3帧）".format(
                        analysis["left_candidate_count"],
                        analysis["right_candidate_count"],
                        analysis["raw_pen_count"],
                        len(analysis["pens"]),
                        min(analysis["stability_frames"], 3),
                    )
                )
                last_status = now
            remaining = frame_interval - (time.monotonic() - started)
            if remaining > 0.0:
                time.sleep(remaining)
    finally:
        try:
            capture.close()
        finally:
            try:
                cv2_module.destroyAllWindows()
            except Exception:
                pass
    print("[PASS] 多支笔识别预览已正常结束")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ROBOTAC多支办公笔双目轮廓识别")
    subparsers = parser.add_subparsers(dest="command", required=True)
    preview = subparsers.add_parser("preview", help="实时识别、三维测量并按键保存")
    preview.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    preview.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    preview.add_argument("--fps", type=float, default=DEFAULT_PREVIEW_FPS)
    preview.add_argument("--min-length-px", type=float, default=45.0)
    preview.add_argument("--max-width-px", type=float, default=45.0)
    preview.add_argument("--min-aspect-ratio", type=float, default=3.0)
    preview.add_argument("--min-box-area-px", type=float, default=250.0)
    preview.add_argument("--roi-top-ratio", type=float, default=0.15)
    preview.add_argument("--roi-bottom-ratio", type=float, default=0.85)
    preview.add_argument("--min-depth-m", type=float, default=0.25)
    preview.add_argument("--max-depth-m", type=float, default=1.20)
    preview.add_argument("--min-pen-length-m", type=float, default=0.08)
    preview.add_argument("--max-pen-length-m", type=float, default=0.22)
    capture = subparsers.add_parser(
        "capture", help="实时显示双目画面并只保存左右PNG数据集"
    )
    capture.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    capture.add_argument("--record-dir", type=Path, default=DEFAULT_DATASET_DIR)
    capture.add_argument("--fps", type=float, default=DEFAULT_PREVIEW_FPS)
    return parser


def main(argv: Sequence[str] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "preview":
            return run_preview(args)
        if args.command == "capture":
            return run_dataset_capture(args)
        raise PenDetectionError("未知命令{}".format(args.command))
    except (PenDetectionError, ValueError) as exc:
        print("[FAIL] {}".format(exc))
        return 1
    except KeyboardInterrupt:
        print("\n[WARN] 操作员中断，识别程序已停止")
        return 130


if __name__ == "__main__":
    sys.exit(main())
