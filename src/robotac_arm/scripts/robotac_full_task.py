#!/usr/bin/env python3
"""ROBOTAC导航、夹取和放置全自动任务编排器。

当前文件先定义严格配置和纯状态机。运动适配器在后续TDD任务中接入；导入
本模块本身不会加载ROS、pymycobot或打开任何设备。
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path


class FullTaskError(RuntimeError):
    """全任务配置、状态或执行错误。"""


ROOT = Path(__file__).resolve().parent
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
STAGE_SPEED_NAMES = {
    "start", "transit", "approach", "lift", "place", "retreat"
}


class MissionState(Enum):
    PRECHECK = "PRECHECK"
    ARMS_START = "ARMS_START"
    NAV_PICKUP = "NAV_PICKUP"
    ARMS_SCAN_SAFE = "ARMS_SCAN_SAFE"
    SCAN_PICKUP = "SCAN_PICKUP"
    PLAN_PICKUP = "PLAN_PICKUP"
    LEFT_RELOCATION = "LEFT_RELOCATION"
    RESCAN_AFTER_RELOCATION = "RESCAN_AFTER_RELOCATION"
    REPLAN = "REPLAN"
    RIGHT_RELOCATION_RESERVED = "RIGHT_RELOCATION_RESERVED"
    DUAL_GRASP = "DUAL_GRASP"
    VERIFY_LIFT = "VERIFY_LIFT"
    NAV_PLACE = "NAV_PLACE"
    VERIFY_LIFT_AFTER_NAV = "VERIFY_LIFT_AFTER_NAV"
    FIXED_PLACE_POSE = "FIXED_PLACE_POSE"
    OPEN_BOTH_GRIPPERS = "OPEN_BOTH_GRIPPERS"
    SAFE_RETREAT = "SAFE_RETREAT"
    DONE = "DONE"
    ABORTING = "ABORTING"
    ABORTED = "ABORTED"


LEGAL_TRANSITIONS = {
    MissionState.PRECHECK: {MissionState.ARMS_START},
    MissionState.ARMS_START: {MissionState.NAV_PICKUP},
    MissionState.NAV_PICKUP: {MissionState.ARMS_SCAN_SAFE},
    MissionState.ARMS_SCAN_SAFE: {MissionState.SCAN_PICKUP},
    MissionState.SCAN_PICKUP: {MissionState.PLAN_PICKUP},
    MissionState.PLAN_PICKUP: {
        MissionState.DUAL_GRASP,
        MissionState.LEFT_RELOCATION,
        MissionState.RIGHT_RELOCATION_RESERVED,
    },
    MissionState.LEFT_RELOCATION: {MissionState.RESCAN_AFTER_RELOCATION},
    MissionState.RESCAN_AFTER_RELOCATION: {MissionState.REPLAN},
    MissionState.REPLAN: {MissionState.DUAL_GRASP},
    MissionState.RIGHT_RELOCATION_RESERVED: set(),
    MissionState.DUAL_GRASP: {MissionState.VERIFY_LIFT},
    MissionState.VERIFY_LIFT: {MissionState.NAV_PLACE},
    MissionState.NAV_PLACE: {MissionState.VERIFY_LIFT_AFTER_NAV},
    MissionState.VERIFY_LIFT_AFTER_NAV: {MissionState.FIXED_PLACE_POSE},
    MissionState.FIXED_PLACE_POSE: {MissionState.OPEN_BOTH_GRIPPERS},
    MissionState.OPEN_BOTH_GRIPPERS: {MissionState.SAFE_RETREAT},
    MissionState.SAFE_RETREAT: {MissionState.DONE},
    MissionState.DONE: set(),
    MissionState.ABORTING: {MissionState.ABORTED},
    MissionState.ABORTED: set(),
}


class MissionContext(object):
    """保存纯状态转换历史；不拥有任何硬件对象。"""

    def __init__(self):
        self.state = MissionState.PRECHECK
        self.failure_reason = None
        self.artifacts = {}
        self.history = [{"state": self.state, "reason": None}]


def _coerce_state(value):
    if isinstance(value, MissionState):
        return value
    try:
        return MissionState(value)
    except (TypeError, ValueError) as exc:
        raise FullTaskError("未知任务状态：{}".format(value)) from exc


def transition(context, target):
    """执行一次合法转换；失败和终态后禁止继续。"""

    if not isinstance(context, MissionContext):
        raise FullTaskError("context必须是MissionContext")
    destination = _coerce_state(target)
    source = context.state
    allowed = set(LEGAL_TRANSITIONS.get(source, set()))
    if source not in (MissionState.DONE, MissionState.ABORTED, MissionState.ABORTING):
        allowed.add(MissionState.ABORTING)
    if destination not in allowed:
        raise FullTaskError(
            "非法任务状态转换：{} -> {}".format(source.value, destination.value)
        )
    context.state = destination
    context.history.append(
        {"state": destination, "reason": context.failure_reason}
    )
    return context


def abort(context, reason):
    """把任何非终态任务完整转换为ABORTING和ABORTED。"""

    if not isinstance(reason, str) or not reason.strip():
        raise FullTaskError("中止原因不能为空")
    if context.state in (MissionState.DONE, MissionState.ABORTED):
        raise FullTaskError("终态任务不能再次中止")
    context.failure_reason = reason.strip()
    if context.state != MissionState.ABORTING:
        transition(context, MissionState.ABORTING)
    transition(context, MissionState.ABORTED)
    return context


def print_stage(text):
    """输出统一且便于现场查看的阶段前缀。"""

    print("[阶段] {}".format(text), flush=True)


def _yaml_module():
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise FullTaskError("运行全任务需要PyYAML：{}".format(exc)) from exc
    return yaml


def _strict_keys(value, required, label):
    if not isinstance(value, dict):
        raise FullTaskError("{}必须是对象".format(label))
    missing = sorted(set(required) - set(value))
    unknown = sorted(set(value) - set(required))
    if missing:
        raise FullTaskError("{}缺少字段：{}".format(label, ",".join(missing)))
    if unknown:
        raise FullTaskError("{}存在未知字段：{}".format(label, ",".join(unknown)))


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FullTaskError("{}必须是有限数值".format(label))
    result = float(value)
    if not math.isfinite(result):
        raise FullTaskError("{}必须是有限数值".format(label))
    return result


def _positive_number(value, label):
    result = _finite_number(value, label)
    if result <= 0.0:
        raise FullTaskError("{}必须大于0".format(label))
    return result


def _positive_integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise FullTaskError("{}必须是正整数".format(label))
    return int(value)


def _probability(value, label):
    result = _finite_number(value, label)
    if result <= 0.0 or result > 1.0:
        raise FullTaskError("{}必须位于(0,1]".format(label))
    return result


def _absolute_path(value, base, label):
    if not isinstance(value, str) or not value.strip():
        raise FullTaskError("{}路径不能为空".format(label))
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return str(path.resolve())


def _pose_group(value, label):
    _strict_keys(value, {"left", "right"}, label)
    result = {}
    for side in ("left", "right"):
        angles = value[side]
        if not isinstance(angles, (list, tuple)) or len(angles) != 6:
            raise FullTaskError("{}.{}必须包含6个关节角".format(label, side))
        result[side] = [
            _finite_number(angle, "{}.{}[{}]".format(label, side, index))
            for index, angle in enumerate(angles)
        ]
    return result


def _named_point(value, label):
    if not isinstance(value, str) or not NAME_PATTERN.fullmatch(value):
        raise FullTaskError("{}导航点名称无效".format(label))
    return value


def validate_config(raw, config_path=None):
    """严格验证并规范化全任务配置，不检查或连接外部设备。"""

    required = {
        "schema_version",
        "status",
        "dual_config",
        "relocation_config",
        "records_directory",
        "navigation",
        "scanner",
        "start_angles_deg",
        "place_angles_deg",
        "safe_angles_deg",
        "relocation",
    }
    _strict_keys(raw, required, "全任务配置")
    if raw["schema_version"] != 2:
        raise FullTaskError("只支持全任务配置schema_version=2")
    if raw["status"] not in ("collecting", "ready"):
        raise FullTaskError("status必须是collecting或ready")

    base = Path(config_path).resolve().parent if config_path else ROOT
    result = copy.deepcopy(raw)
    result["dual_config"] = _absolute_path(
        raw["dual_config"], base, "dual_config"
    )
    result["relocation_config"] = _absolute_path(
        raw["relocation_config"], base, "relocation_config"
    )
    result["records_directory"] = _absolute_path(
        raw["records_directory"], base, "records_directory"
    )

    navigation_required = {
        "points_config", "pickup_point", "place_point", "two_stage"
    }
    navigation = raw["navigation"]
    _strict_keys(navigation, navigation_required, "navigation")
    if not isinstance(navigation["two_stage"], bool):
        raise FullTaskError("navigation.two_stage必须是布尔值")
    result["navigation"] = {
        "points_config": _absolute_path(
            navigation["points_config"], base, "navigation.points_config"
        ),
        "pickup_point": _named_point(
            navigation["pickup_point"], "navigation.pickup_point"
        ),
        "place_point": _named_point(
            navigation["place_point"], "navigation.place_point"
        ),
        "two_stage": navigation["two_stage"],
    }

    scanner_required = {
        "script", "model", "calibration", "config", "records_directory",
        "confidence", "iou", "imgsz", "device", "stable_frames",
        "view_timeout_s",
    }
    scanner = raw["scanner"]
    _strict_keys(scanner, scanner_required, "scanner")
    if not isinstance(scanner["device"], str) or not scanner["device"].strip():
        raise FullTaskError("scanner.device不能为空")
    result["scanner"] = {
        "script": _absolute_path(scanner["script"], base, "scanner.script"),
        "model": _absolute_path(scanner["model"], base, "scanner.model"),
        "calibration": _absolute_path(
            scanner["calibration"], base, "scanner.calibration"
        ),
        "config": _absolute_path(scanner["config"], base, "scanner.config"),
        "records_directory": _absolute_path(
            scanner["records_directory"], base, "scanner.records_directory"
        ),
        "confidence": _probability(scanner["confidence"], "scanner.confidence"),
        "iou": _probability(scanner["iou"], "scanner.iou"),
        "imgsz": _positive_integer(scanner["imgsz"], "scanner.imgsz"),
        "device": scanner["device"].strip(),
        "stable_frames": _positive_integer(
            scanner["stable_frames"], "scanner.stable_frames"
        ),
        "view_timeout_s": _positive_number(
            scanner["view_timeout_s"], "scanner.view_timeout_s"
        ),
    }

    for group in ("start_angles_deg", "place_angles_deg", "safe_angles_deg"):
        result[group] = _pose_group(raw[group], group)

    relocation = raw["relocation"]
    _strict_keys(
        relocation, {"left_to_right", "right_to_left"}, "relocation"
    )
    if any(not isinstance(relocation[key], bool) for key in relocation):
        raise FullTaskError("relocation开关必须是布尔值")
    if not relocation["left_to_right"]:
        raise FullTaskError("当前全任务要求启用左到右搬运")
    if relocation["right_to_left"]:
        raise FullTaskError("右到左搬运尚未实现，right_to_left必须为false")
    result["relocation"] = dict(relocation)
    return result


def load_config(path):
    source = Path(path).resolve()
    try:
        payload = _yaml_module().safe_load(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FullTaskError("无法读取全任务配置：{}".format(source)) from exc
    return validate_config(payload, source)


def require_ready(config):
    if config.get("status") != "ready":
        raise FullTaskError("全任务配置仍为collecting，不能执行真实任务")
    return config


def canonical_sha256(value):
    """返回配置和记录共用的规范化SHA-256。"""

    import hashlib

    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _navigation_result_dict(value):
    if isinstance(value, dict):
        return dict(value)
    if value is None:
        return {}
    fields = ("passed", "stopped", "point_name", "return_code", "message")
    return {
        field: getattr(value, field)
        for field in fields
        if hasattr(value, field)
    }


def run_navigation(context, config, leg, navigator, cancel_fn):
    """在严格状态门控下执行pickup或place命名点导航。"""

    if leg == "pickup":
        required_state = MissionState.ARMS_START
        target_state = MissionState.NAV_PICKUP
        point_name = config["navigation"]["pickup_point"]
        label = "导航到抓取点"
    elif leg == "place":
        required_state = MissionState.VERIFY_LIFT
        target_state = MissionState.NAV_PLACE
        point_name = config["navigation"]["place_point"]
        label = "保持lift姿态导航到放置区"
    else:
        raise FullTaskError("未知导航阶段：{}".format(leg))
    if context.state != required_state:
        raise FullTaskError(
            "{}导航要求当前状态为{}，实际为{}".format(
                leg, required_state.value, context.state.value
            )
        )

    transition(context, target_state)
    print_stage(label)
    try:
        raw_result = navigator(
            config_path=config["navigation"]["points_config"],
            name=point_name,
            execute=True,
            record_dir=str(Path(config["records_directory"]) / "navigation"),
            two_stage=config["navigation"]["two_stage"],
        )
        result = _navigation_result_dict(raw_result)
        if result.get("passed") is not True or result.get("stopped") is not True:
            raise FullTaskError(
                "{}导航失败或未确认停车：{}".format(
                    leg, result.get("message", "结果不完整")
                )
            )
        return result
    except Exception as exc:
        try:
            cancel_fn()
        except Exception:
            pass
        reason = "{}导航失败：{}".format(leg, exc)
        abort(context, reason)
        if isinstance(exc, FullTaskError):
            raise FullTaskError(reason) from exc
        raise FullTaskError(reason) from exc


def move_arms_to_scan_safe(
    context,
    config,
    arms,
    dual_config,
    motion_executor,
):
    """精定位完成后同步移动双臂，全部到位后才允许启动扫描。"""

    if context.state != MissionState.NAV_PICKUP:
        raise FullTaskError("扫描安全姿态要求当前状态为NAV_PICKUP")
    transition(context, MissionState.ARMS_SCAN_SAFE)
    print_stage("双臂移动到视觉扫描安全姿态")
    try:
        motion = motion_executor(
            arms,
            config["safe_angles_deg"],
            dual_config,
            speed=_stage_motion_speed(dual_config, "transit"),
        )
        feedback = _verify_arm_targets(
            arms,
            config["safe_angles_deg"],
            dual_config["motion"]["joint_arrival_tolerance_deg"],
            "视觉扫描安全姿态",
        )
        return {"result": "passed", "motion": motion, "feedback": feedback}
    except Exception as exc:
        if context.state not in (MissionState.ABORTING, MissionState.ABORTED):
            abort(context, "视觉扫描安全姿态失败：{}".format(exc))
        if isinstance(exc, FullTaskError):
            raise
        raise FullTaskError("视觉扫描安全姿态失败：{}".format(exc)) from exc


def _aware_datetime(value, label):
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            result = datetime.fromisoformat(text)
        except ValueError as exc:
            raise FullTaskError("{}时间格式无效".format(label)) from exc
    else:
        raise FullTaskError("{}时间格式无效".format(label))
    if result.tzinfo is None:
        result = result.astimezone()
    return result.astimezone(timezone.utc)


def _assert_finite_tree(value, label="扫描结果"):
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise FullTaskError("{}包含非有限数值".format(label))
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_tree(item, "{}[{}]".format(label, index))
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_tree(item, "{}.{}".format(label, key))
        return
    raise FullTaskError("{}包含不支持的数据类型".format(label))


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path):
    """公开的只读文件哈希接口，供任务记录和离线测试共用。"""

    return _file_sha256(path)


def capture_scan(
    context,
    config,
    scanner,
    previous_scan_sha256=None,
    release_time=None,
    now_fn=lambda: datetime.now(timezone.utc),
    token_fn=lambda: uuid.uuid4().hex,
):
    """在正确状态下采集并绑定唯一的新扫描JSON。"""

    if context.state == MissionState.ARMS_SCAN_SAFE:
        target_state = MissionState.SCAN_PICKUP
        prefix = "pickup"
        label = "扫描桌面笔目标"
    elif context.state == MissionState.LEFT_RELOCATION:
        target_state = MissionState.RESCAN_AFTER_RELOCATION
        prefix = "relocation"
        label = "搬运后重新扫描"
        if release_time is None:
            raise FullTaskError("搬运后扫描缺少释放时间")
    else:
        raise FullTaskError(
            "扫描要求当前状态为ARMS_SCAN_SAFE或LEFT_RELOCATION，实际为{}".format(
                context.state.value
            )
        )

    started_at = _aware_datetime(now_fn(), "扫描开始")
    token = str(token_fn()).strip()
    if not token or not re.fullmatch(r"[A-Za-z0-9_-]+", token):
        raise FullTaskError("扫描运行标识无效")
    directory = (
        Path(config["scanner"]["records_directory"])
        / "{}_{}".format(prefix, token)
    )
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise FullTaskError("无法建立唯一扫描目录：{}".format(directory)) from exc

    transition(context, target_state)
    print_stage(label)
    try:
        scanner_config = config["scanner"]
        runtime_result = scanner(
            script=scanner_config["script"],
            model=scanner_config["model"],
            calibration=scanner_config["calibration"],
            config=scanner_config["config"],
            record_dir=str(directory),
            confidence=scanner_config["confidence"],
            iou=scanner_config["iou"],
            imgsz=scanner_config["imgsz"],
            device=scanner_config["device"],
            stable_frames=scanner_config["stable_frames"],
            view_timeout_s=scanner_config["view_timeout_s"],
            execute=True,
        )
        if not isinstance(runtime_result, dict):
            raise FullTaskError("扫描器未返回结构化结果")
        files = sorted(directory.glob("*.json"))
        if len(files) != 1:
            raise FullTaskError(
                "本次扫描必须生成唯一JSON，实际为{}个".format(len(files))
            )
        reported = runtime_result.get("result_file")
        if not isinstance(reported, str) or Path(reported).resolve() != files[0].resolve():
            raise FullTaskError("扫描器返回路径与唯一结果JSON不一致")
        try:
            payload = json.loads(files[0].read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FullTaskError("无法读取本次扫描JSON") from exc
        if not isinstance(payload, dict):
            raise FullTaskError("扫描JSON顶层必须是对象")
        _assert_finite_tree(payload)
        captured_at = _aware_datetime(payload.get("created_at"), "扫描捕获")
        if captured_at < started_at:
            raise FullTaskError("扫描时间早于本次扫描开始，拒绝旧扫描")
        if release_time is not None:
            released_at = _aware_datetime(release_time, "搬运释放")
            if captured_at <= released_at:
                raise FullTaskError("搬运后扫描必须晚于成功释放时间")
        scan_hash = _file_sha256(files[0])
        if previous_scan_sha256 is not None and scan_hash == previous_scan_sha256:
            raise FullTaskError("搬运后扫描内容与原扫描相同")
        return {
            "scan_path": str(files[0].resolve()),
            "scan_sha256": scan_hash,
            "captured_at": captured_at.isoformat(),
            "scan": payload,
            "runtime_result": runtime_result,
        }
    except Exception as exc:
        reason = "扫描失败：{}".format(exc)
        abort(context, reason)
        if isinstance(exc, FullTaskError):
            raise FullTaskError(reason) from exc
        raise FullTaskError(reason) from exc


def _validate_scan_binding(scan_result):
    if not isinstance(scan_result, dict):
        raise FullTaskError("扫描绑定必须是对象")
    path_value = scan_result.get("scan_path")
    expected_hash = scan_result.get("scan_sha256")
    payload = scan_result.get("scan")
    if not isinstance(path_value, str) or not isinstance(expected_hash, str):
        raise FullTaskError("扫描绑定缺少路径或哈希")
    path = Path(path_value)
    if not path.is_file():
        raise FullTaskError("扫描JSON不存在：{}".format(path))
    actual_hash = _file_sha256(path)
    if actual_hash != expected_hash:
        raise FullTaskError("扫描文件哈希与绑定记录不一致")
    try:
        actual_payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FullTaskError("无法复核扫描JSON") from exc
    if actual_payload != payload:
        raise FullTaskError("扫描内容与绑定记录不一致")
    _assert_finite_tree(actual_payload)
    return actual_payload


def _validate_plan_identity(plan):
    if not isinstance(plan, dict):
        raise FullTaskError("双臂规划器必须返回对象")
    plan_id = plan.get("plan_id")
    if plan_id is not None:
        body = copy.deepcopy(plan)
        body.pop("plan_id", None)
        if not isinstance(plan_id, str) or plan_id != canonical_sha256(body):
            raise FullTaskError("双臂计划plan_id哈希校验失败")
    return canonical_sha256(plan)


def _require_two_arm_assignments(plan):
    assignments = plan.get("assignments")
    if not isinstance(assignments, list) or len(assignments) != 2:
        raise FullTaskError("最终双臂计划必须恰好包含两个assignment")
    arms = [item.get("arm") for item in assignments if isinstance(item, dict)]
    if sorted(arms) != ["left", "right"]:
        raise FullTaskError("最终双臂计划必须左右臂各一个assignment")


def plan_pickup(
    context,
    scan_result,
    planner,
    validator,
    unsupported_motion_fn=None,
):
    """复用第一阶段规划器，并按笔分布选择唯一任务分支。"""

    if context.state == MissionState.SCAN_PICKUP:
        planning_state = MissionState.PLAN_PICKUP
        replanning = False
    elif context.state == MissionState.RESCAN_AFTER_RELOCATION:
        planning_state = MissionState.REPLAN
        replanning = True
    else:
        raise FullTaskError(
            "双臂规划要求当前状态为SCAN_PICKUP或RESCAN_AFTER_RELOCATION"
        )
    transition(context, planning_state)
    print_stage("根据扫描生成双臂夹取计划")
    try:
        scan = _validate_scan_binding(scan_result)
        plan = planner(scan)
        validator(plan)
        plan_hash = _validate_plan_identity(plan)
        context.artifacts["scan_sha256"] = scan_result["scan_sha256"]
        context.artifacts["dual_plan_sha256"] = plan_hash
        if isinstance(plan.get("plan_id"), str):
            context.artifacts["dual_plan_id"] = plan["plan_id"]

        mode = plan.get("mode")
        if mode in ("parallel", "sequential"):
            _require_two_arm_assignments(plan)
            transition(context, MissionState.DUAL_GRASP)
            return {"plan": plan, "branch": "dual_grasp"}
        if mode == "relocation_required" and not replanning:
            source_arm = plan.get("source_arm")
            if source_arm == "left":
                transition(context, MissionState.LEFT_RELOCATION)
                return {"plan": plan, "branch": "left_to_right"}
            if source_arm == "right":
                transition(context, MissionState.RIGHT_RELOCATION_RESERVED)
                reason = "右到左搬运尚未实现，本次不执行任何镜像或猜测运动"
                abort(context, reason)
                raise FullTaskError(reason)
            raise FullTaskError("relocation_required缺少有效source_arm")
        if replanning and mode == "relocation_required":
            raise FullTaskError("搬运后重新规划仍要求跨区搬运")
        raise FullTaskError("当前双臂计划模式不能完成双笔任务：{}".format(mode))
    except Exception as exc:
        if context.state not in (MissionState.ABORTING, MissionState.ABORTED):
            abort(context, "双臂规划失败：{}".format(exc))
        if isinstance(exc, FullTaskError):
            raise
        raise FullTaskError("双臂规划失败：{}".format(exc)) from exc


def run_left_relocation(context, dual_plan, adapter):
    """调用已验证左到右搬运适配器，并复核完整阶段证据。"""

    if context.state != MissionState.LEFT_RELOCATION:
        raise FullTaskError("左到右搬运要求当前状态为LEFT_RELOCATION")
    if (
        not isinstance(dual_plan, dict)
        or dual_plan.get("mode") != "relocation_required"
        or dual_plan.get("source_arm") != "left"
    ):
        raise FullTaskError("左到右搬运需要source_arm=left的同侧双笔计划")
    print_stage("左臂搬运左侧多余笔")
    try:
        result = adapter(
            dual_plan=dual_plan,
            confirmation_mode="automatic",
        )
        if not isinstance(result, dict):
            raise FullTaskError("搬运适配器未返回结构化结果")
        if result.get("source_arm") != "left":
            raise FullTaskError("搬运结果source_arm不是left")
        if result.get("confirmation_mode") != "automatic":
            raise FullTaskError("搬运未使用automatic确认模式")
        records = result.get("records")
        if not isinstance(records, list) or len(records) != 3:
            raise FullTaskError("搬运必须包含pickup、transfer、release三项记录")
        expected = (
            ("pickup", "lift"),
            ("transfer", "preplace"),
            ("release", "safe_transfer"),
        )
        for record, (command, final_stage) in zip(records, expected):
            if (
                not isinstance(record, dict)
                or record.get("command") != command
                or record.get("result") != "passed"
                or record.get("final_stage") != final_stage
            ):
                raise FullTaskError("搬运阶段顺序、结果或终态无效")
        if (
            result.get("rescan_required") is not True
            or records[-1].get("rescan_required") is not True
        ):
            raise FullTaskError("搬运释放后必须要求重新扫描")
        plan_id = result.get("relocation_plan_id")
        if not isinstance(plan_id, str) or len(plan_id) != 64:
            raise FullTaskError("搬运结果缺少有效relocation_plan_id")
        released_at = _aware_datetime(result.get("release_time"), "搬运释放")
        context.artifacts["relocation_plan_id"] = plan_id
        context.artifacts["relocation_release_time"] = released_at.isoformat()
        return result
    except Exception as exc:
        if context.state not in (MissionState.ABORTING, MissionState.ABORTED):
            abort(context, "左到右搬运失败：{}".format(exc))
        if isinstance(exc, FullTaskError):
            raise
        raise FullTaskError("左到右搬运失败：{}".format(exc)) from exc


def _two_arm_lift_targets(plan):
    _require_two_arm_assignments(plan)
    targets = {}
    try:
        for assignment in plan["assignments"]:
            side = assignment["arm"]
            angles = assignment["candidate"]["plan"]["joint_waypoints"]["lift"][
                "angles_deg"
            ]
            if not isinstance(angles, (list, tuple)) or len(angles) != 6:
                raise FullTaskError("{}臂lift目标必须包含6个关节角".format(side))
            targets[side] = [
                _finite_number(value, "{}.lift[{}]".format(side, index))
                for index, value in enumerate(angles)
            ]
    except (KeyError, TypeError) as exc:
        raise FullTaskError("双臂计划缺少动态lift目标") from exc
    return targets


def _controller_error_clear(value):
    if value in (0, False):
        return True
    if isinstance(value, (list, tuple)) and value:
        return all(
            not isinstance(item, bool)
            and isinstance(item, (int, float))
            and math.isfinite(float(item))
            and float(item) == 0.0
            for item in value
        )
    return False


def _verify_arm_targets(arms, targets, tolerance, label):
    if not isinstance(arms, dict) or set(arms) != {"left", "right"}:
        raise FullTaskError("{}要求左右臂均已连接".format(label))
    tolerance = _positive_number(tolerance, "关节到位容差")
    feedback = {}
    for side in ("left", "right"):
        arm = arms[side]
        try:
            power = arm.is_power_on()
            moving = arm.is_moving()
            error = arm.get_error_information()
            angles = arm.get_angles()
        except Exception as exc:
            raise FullTaskError("{}臂{}反馈读取失败：{}".format(side, label, exc)) from exc
        if power not in (1, True):
            raise FullTaskError("{}臂{}检查发现未上电".format(side, label))
        if moving not in (0, False):
            raise FullTaskError("{}臂{}检查发现仍在运动".format(side, label))
        if not _controller_error_clear(error):
            raise FullTaskError("{}臂{}检查发现控制器错误：{}".format(side, label, error))
        if not isinstance(angles, (list, tuple)) or len(angles) != 6:
            raise FullTaskError("{}臂{}反馈必须包含6个关节角".format(side, label))
        actual = [
            _finite_number(value, "{}臂{}反馈[{}]".format(side, label, index))
            for index, value in enumerate(angles)
        ]
        maximum = max(
            abs(value - expected)
            for value, expected in zip(actual, targets[side])
        )
        if maximum > tolerance:
            raise FullTaskError(
                "{}臂偏离{}目标：最大误差{:.2f}度超过{:.2f}度".format(
                    side, label, maximum, tolerance
                )
            )
        feedback[side] = actual
    return feedback


def _automatic_close_records(result):
    close = result.get("close") if isinstance(result, dict) else None
    if isinstance(close, dict):
        records = [close]
    else:
        sequential = result.get("sequential") if isinstance(result, dict) else None
        if not isinstance(sequential, dict):
            raise FullTaskError("双臂夹取结果缺少闭爪记录")
        records = [sequential.get("left_close"), sequential.get("right_close")]
    for record in records:
        if not isinstance(record, dict):
            raise FullTaskError("双臂夹取闭爪记录无效")
        if record.get("confirmation_mode") != "automatic":
            raise FullTaskError("全任务闭爪未使用automatic确认模式")
        if record.get("operator_confirmed") is True:
            raise FullTaskError("自动模式不得伪造operator_confirmed=true")
        hold = record.get("hold_s")
        if isinstance(hold, bool) or not isinstance(hold, (int, float)) or hold < 3.0:
            raise FullTaskError("自动模式闭爪保持时间不足3秒")
    return records


def run_dual_grasp(context, plan, arms, dual_config, executor):
    """以自动确认模式执行第一阶段夹取并停在不可变动态lift。"""

    if context.state != MissionState.DUAL_GRASP:
        raise FullTaskError("双臂夹取要求当前状态为DUAL_GRASP")
    if not isinstance(plan, dict) or plan.get("mode") not in ("parallel", "sequential"):
        raise FullTaskError("双臂夹取只接受parallel或sequential计划")
    _require_two_arm_assignments(plan)
    _two_arm_lift_targets(plan)
    print_stage("双臂夹取并抬升")
    try:
        result = executor(
            plan=plan,
            arms=arms,
            config=dual_config,
            confirmation_mode="automatic",
        )
        if not isinstance(result, dict) or result.get("result") != "passed":
            raise FullTaskError("双臂夹取执行结果无效")
        if result.get("final_stage") != "lift" or result.get("final_stages") != {
            "left": "lift",
            "right": "lift",
        }:
            raise FullTaskError("双臂夹取没有停在左右动态lift")
        _automatic_close_records(result)
        transition(context, MissionState.VERIFY_LIFT)
        return result
    except Exception as exc:
        if context.state not in (MissionState.ABORTING, MissionState.ABORTED):
            abort(context, "双臂夹取失败：{}".format(exc))
        if isinstance(exc, FullTaskError):
            raise
        raise FullTaskError("双臂夹取失败：{}".format(exc)) from exc


def verify_lift_gate(context, plan, arms, dual_config, after_navigation=False):
    """在放置区导航前后复核同一份第一阶段动态lift。"""

    expected_state = MissionState.NAV_PLACE if after_navigation else MissionState.VERIFY_LIFT
    if context.state != expected_state:
        raise FullTaskError(
            "lift检查要求当前状态为{}，实际为{}".format(
                expected_state.value, context.state.value
            )
        )
    try:
        tolerance = dual_config["motion"]["joint_arrival_tolerance_deg"]
        feedback = _verify_arm_targets(
            arms,
            _two_arm_lift_targets(plan),
            tolerance,
            "动态lift",
        )
        if after_navigation:
            transition(context, MissionState.VERIFY_LIFT_AFTER_NAV)
        context.artifacts[
            "lift_feedback_after_navigation" if after_navigation else "lift_feedback_before_navigation"
        ] = feedback
        return feedback
    except Exception as exc:
        if context.state not in (MissionState.ABORTING, MissionState.ABORTED):
            abort(context, "动态lift检查失败：{}".format(exc))
        if isinstance(exc, FullTaskError):
            raise
        raise FullTaskError("动态lift检查失败：{}".format(exc)) from exc


def _stage_motion_speed(dual_config, stage):
    """Select one validated arm-motion speed from a loaded dual config."""

    if stage not in STAGE_SPEED_NAMES:
        raise FullTaskError("未知运动速度阶段：{}".format(stage))
    if not isinstance(dual_config, dict) or not isinstance(
        dual_config.get("motion"), dict
    ):
        raise FullTaskError("双臂配置缺少motion速度配置")
    motion = dual_config["motion"]
    stage_speeds = motion.get("stage_speeds", {})
    if not isinstance(stage_speeds, dict):
        raise FullTaskError("motion.stage_speeds必须是字典")
    speed = stage_speeds.get(stage, motion.get("speed"))
    if type(speed) is not int or not 1 <= speed <= 100:
        raise FullTaskError("{}阶段速度必须是1..100的整数".format(stage))
    return speed


def run_fixed_place(
    context,
    config,
    arms,
    dual_config,
    motion_executor,
    open_executor,
):
    """固定放置、整数开爪并撤离；任何失败均阻止后续步骤。"""

    if context.state != MissionState.VERIFY_LIFT_AFTER_NAV:
        raise FullTaskError("固定放置要求先通过导航后的lift检查")
    try:
        tolerance = dual_config["motion"]["joint_arrival_tolerance_deg"]
        gripper = dual_config["gripper"]
        open_value = gripper["open_value"]
        speed = gripper["speed"]
        if (
            isinstance(open_value, bool)
            or not isinstance(open_value, (int, float))
            or not math.isfinite(float(open_value))
            or not float(open_value).is_integer()
        ):
            raise FullTaskError("夹爪open_value必须是整数协议值")
        if isinstance(speed, bool) or not isinstance(speed, int):
            raise FullTaskError("夹爪speed必须是整数协议值")

        transition(context, MissionState.FIXED_PLACE_POSE)
        print_stage("双臂移动到固定放置姿态")
        place_motion = motion_executor(
            arms,
            config["place_angles_deg"],
            dual_config,
            speed=_stage_motion_speed(dual_config, "place"),
        )
        place_feedback = _verify_arm_targets(
            arms, config["place_angles_deg"], tolerance, "固定放置"
        )

        transition(context, MissionState.OPEN_BOTH_GRIPPERS)
        print_stage("双臂打开夹爪")
        open_executor(arms, int(open_value), speed)

        transition(context, MissionState.SAFE_RETREAT)
        print_stage("双臂撤离到安全姿态")
        retreat_motion = motion_executor(
            arms,
            config["safe_angles_deg"],
            dual_config,
            speed=_stage_motion_speed(dual_config, "retreat"),
        )
        retreat_feedback = _verify_arm_targets(
            arms, config["safe_angles_deg"], tolerance, "安全撤离"
        )
        transition(context, MissionState.DONE)
        return {
            "result": "passed",
            "final_stage": "safe_retreat",
            "place_motion": place_motion,
            "place_feedback": place_feedback,
            "open_value": int(open_value),
            "retreat_motion": retreat_motion,
            "retreat_feedback": retreat_feedback,
        }
    except Exception as exc:
        if context.state not in (MissionState.ABORTING, MissionState.ABORTED):
            abort(context, "固定放置失败：{}".format(exc))
        if isinstance(exc, FullTaskError):
            raise
        raise FullTaskError("固定放置失败：{}".format(exc)) from exc


def _json_safe(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class MissionJournal(object):
    """唯一运行目录中的追加事件日志和原子任务摘要。"""

    def __init__(
        self,
        records_directory,
        token_fn=lambda: uuid.uuid4().hex,
        now_fn=lambda: datetime.now(timezone.utc),
    ):
        token = str(token_fn()).strip()
        if not token or not re.fullmatch(r"[A-Za-z0-9_-]+", token):
            raise FullTaskError("全任务运行标识无效")
        self.run_id = token
        self.now_fn = now_fn
        self.run_directory = Path(records_directory) / "runs" / token
        try:
            self.run_directory.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise FullTaskError(
                "无法建立唯一全任务目录：{}".format(self.run_directory)
            ) from exc
        self.events_path = self.run_directory / "events.jsonl"
        self.summary_path = self.run_directory / "summary.json"
        self._history_count = 0

    def append_event(self, event_type, payload):
        event = {
            "recorded_utc": _aware_datetime(
                self.now_fn(), "事件记录"
            ).isoformat(),
            "event": str(event_type),
        }
        event.update(_json_safe(payload))
        encoded = json.dumps(
            event, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        try:
            with self.events_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(encoded + "\n")
                handle.flush()
        except OSError as exc:
            raise FullTaskError("无法追加全任务事件日志") from exc
        return event

    def record_context(self, context):
        if not isinstance(context, MissionContext):
            raise FullTaskError("日志context必须是MissionContext")
        for item in context.history[self._history_count :]:
            self.append_event(
                "state",
                {
                    "state": item["state"].value,
                    "reason": item.get("reason"),
                },
            )
        self._history_count = len(context.history)

    def finalize(self, context, outcome=None, artifacts=None):
        self.record_context(context)
        payload = {
            "schema_version": 1,
            "run_id": self.run_id,
            "outcome": outcome or mission_outcome(context),
            "final_state": context.state.value,
            "failure_reason": context.failure_reason,
            "state_history": [
                {
                    "state": item["state"].value,
                    "reason": item.get("reason"),
                }
                for item in context.history
            ],
            "artifacts": _json_safe(
                dict(context.artifacts if artifacts is None else artifacts)
            ),
        }
        temporary = self.run_directory / "summary.json.tmp"
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.summary_path)
        except OSError as exc:
            raise FullTaskError("无法原子写入全任务摘要") from exc
        return self.summary_path


def mission_outcome(context):
    states = [item["state"] for item in context.history]
    if context.state == MissionState.DONE:
        return "passed"
    if MissionState.RIGHT_RELOCATION_RESERVED in states:
        return "reserved_right"
    if context.state == MissionState.ABORTED:
        return "aborted"
    return "failed"


def run_with_cleanup(operation, arms, stop_arms_fn, cancel_navigation_fn):
    """执行操作；异常时先取消导航，再尽力停止所有已连接机械臂。"""

    try:
        return operation()
    except BaseException:
        try:
            cancel_navigation_fn()
        except Exception:
            pass
        try:
            stop_arms_fn(arms)
        except Exception:
            pass
        raise


def run_argument_command(arguments, runner=subprocess.run):
    """仅接受参数列表，禁止把路径拼成shell命令字符串。"""

    if not isinstance(arguments, list) or not arguments or any(
        not isinstance(item, str) for item in arguments
    ):
        raise FullTaskError("外部命令必须是非空字符串参数列表")
    result = runner(arguments, check=False)
    return int(result if isinstance(result, int) else result.returncode)


def _record_mission_artifacts(context, config, relocation_result=None):
    context.artifacts["config_sha256"] = canonical_sha256(config)
    if relocation_result is not None:
        plan_id = relocation_result.get("relocation_plan_id")
        if isinstance(plan_id, str):
            context.artifacts["relocation_plan_sha256"] = plan_id


def run_automatic_mission(config, runtime, journal):
    """用注入适配器执行完整自动状态机；本函数本身不导入真机库。"""

    normalized = require_ready(validate_config(config))
    required_runtime = {
        "arms", "dual_config", "start_motion", "navigator",
        "cancel_navigation", "scanner", "planner", "plan_validator",
        "relocation", "dual_grasp", "motion", "open_grippers", "stop_arms",
    }
    if not isinstance(runtime, dict) or not required_runtime.issubset(runtime):
        missing = sorted(required_runtime - set(runtime or {}))
        raise FullTaskError("全任务运行适配器缺少：{}".format(",".join(missing)))
    context = MissionContext()
    arms = runtime["arms"]
    dual_config = runtime["dual_config"]
    _record_mission_artifacts(context, normalized)
    journal.record_context(context)

    def sync():
        journal.record_context(context)

    try:
        transition(context, MissionState.ARMS_START)
        print_stage("双臂移动到任务起始姿态")
        runtime["start_motion"](
            arms,
            normalized["start_angles_deg"],
            dual_config,
            speed=_stage_motion_speed(dual_config, "start"),
        )
        _verify_arm_targets(
            arms,
            normalized["start_angles_deg"],
            dual_config["motion"]["joint_arrival_tolerance_deg"],
            "任务起始姿态",
        )
        sync()

        navigation_pickup = run_navigation(
            context,
            normalized,
            "pickup",
            runtime["navigator"],
            runtime["cancel_navigation"],
        )
        context.artifacts["navigation_pickup"] = navigation_pickup
        journal.append_event("navigation", {"leg": "pickup", "result": navigation_pickup})
        sync()

        move_arms_to_scan_safe(
            context,
            normalized,
            arms,
            dual_config,
            runtime["motion"],
        )
        sync()

        scan_result = capture_scan(context, normalized, runtime["scanner"])
        journal.append_event("scan", {
            "phase": "pickup",
            "scan_path": scan_result["scan_path"],
            "scan_sha256": scan_result["scan_sha256"],
        })
        sync()
        branch = plan_pickup(
            context,
            scan_result,
            runtime["planner"],
            runtime["plan_validator"],
        )
        journal.append_event("dual_plan", {
            "branch": branch["branch"],
            "mode": branch["plan"].get("mode"),
            "dual_plan_sha256": context.artifacts.get("dual_plan_sha256"),
        })
        sync()
        plan = branch["plan"]

        if branch["branch"] == "left_to_right":
            relocation_result = run_left_relocation(
                context, plan, runtime["relocation"]
            )
            _record_mission_artifacts(context, normalized, relocation_result)
            context.artifacts["relocation_result"] = relocation_result
            journal.append_event("relocation", relocation_result)
            scan_result = capture_scan(
                context,
                normalized,
                runtime["scanner"],
                previous_scan_sha256=scan_result["scan_sha256"],
                release_time=relocation_result["release_time"],
            )
            journal.append_event("scan", {
                "phase": "after_relocation",
                "scan_path": scan_result["scan_path"],
                "scan_sha256": scan_result["scan_sha256"],
            })
            sync()
            branch = plan_pickup(
                context,
                scan_result,
                runtime["planner"],
                runtime["plan_validator"],
            )
            journal.append_event("dual_plan", {
                "branch": branch["branch"],
                "mode": branch["plan"].get("mode"),
                "dual_plan_sha256": context.artifacts.get("dual_plan_sha256"),
            })
            sync()
            plan = branch["plan"]

        grasp_result = run_dual_grasp(
            context, plan, arms, dual_config, runtime["dual_grasp"]
        )
        context.artifacts["dual_grasp_result"] = grasp_result
        journal.append_event("dual_grasp", grasp_result)
        sync()
        lift_before = verify_lift_gate(context, plan, arms, dual_config)
        journal.append_event("lift_feedback", {
            "phase": "before_navigation", "angles_deg": lift_before
        })
        sync()
        navigation_place = run_navigation(
            context,
            normalized,
            "place",
            runtime["navigator"],
            runtime["cancel_navigation"],
        )
        context.artifacts["navigation_place"] = navigation_place
        journal.append_event("navigation", {"leg": "place", "result": navigation_place})
        sync()
        lift_after = verify_lift_gate(
            context, plan, arms, dual_config, after_navigation=True
        )
        journal.append_event("lift_feedback", {
            "phase": "after_navigation", "angles_deg": lift_after
        })
        sync()
        place_result = run_fixed_place(
            context,
            normalized,
            arms,
            dual_config,
            runtime["motion"],
            runtime["open_grippers"],
        )
        context.artifacts["fixed_place_result"] = place_result
        journal.append_event("fixed_place", place_result)
        sync()
        journal.finalize(context, outcome="passed")
        return context
    except BaseException:
        if context.state not in (
            MissionState.ABORTING,
            MissionState.ABORTED,
            MissionState.DONE,
        ):
            try:
                abort(context, "全任务异常中止")
            except Exception:
                pass
        try:
            runtime["cancel_navigation"]()
        except Exception:
            pass
        try:
            runtime["stop_arms"](arms)
        except Exception:
            pass
        journal.finalize(context)
        raise


def run_start_check(config, runtime):
    """只执行并验证双臂任务起始姿态，不进入导航或后续状态机。"""

    normalized = require_ready(validate_config(config))
    required_runtime = {"arms", "dual_config", "start_motion", "stop_arms"}
    if not isinstance(runtime, dict) or not required_runtime.issubset(runtime):
        missing = sorted(required_runtime - set(runtime or {}))
        raise FullTaskError("起始姿态测试适配器缺少：{}".format(",".join(missing)))
    arms = runtime["arms"]
    try:
        print_stage("双臂移动到任务起始姿态（独立测试）")
        runtime["start_motion"](
            arms,
            normalized["start_angles_deg"],
            runtime["dual_config"],
            speed=_stage_motion_speed(runtime["dual_config"], "start"),
        )
        _verify_arm_targets(
            arms,
            normalized["start_angles_deg"],
            runtime["dual_config"]["motion"]["joint_arrival_tolerance_deg"],
            "任务起始姿态",
        )
        return {
            "command": "start-check",
            "result": "passed",
            "start_angles_deg": normalized["start_angles_deg"],
        }
    finally:
        runtime["stop_arms"](arms)


def adaptive_visual_step(observation, calibration):
    """6D error -> joint correction, with a measured opening-dependent TCP."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    def array(value, shape, name):
        a = np.asarray(value, dtype=float)
        if a.shape != shape or not np.isfinite(a).all():
            raise FullTaskError("Invalid adaptive input: " + name)
        return a
    def unit(value):
        a = array(value, (3,), "direction")
        if np.linalg.norm(a) < 1e-8:
            raise FullTaskError("Zero adaptive direction")
        return a / np.linalg.norm(a)
    def skew(v):
        x, y, z = v
        return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    out = {"actuator_commands_sent": False, "state": "calibration_required"}
    required = ["tool_body_center_camera_m", "tool_body_rotation_camera",
                "target_center_camera_m", "target_axis_camera_unit",
                "table_normal_camera_unit", "joint_angles_deg", "gripper_value"]
    missing = [k for k in required if k not in observation]
    if missing:
        return dict(out, missing_observations=missing)
    missing = [k for k in ["body_jacobian_verified", "tcp_curve_verified"] if not calibration.get(k)]
    if missing:
        return dict(out, missing_calibration=missing)
    q = array(observation["joint_angles_deg"], (6,), "joints")
    anchor = array(calibration["joint_anchor_deg"], (6,), "Jacobian anchor")
    if np.max(np.abs(q - anchor)) > calibration.get("model_radius_deg", 8.):
        return dict(out, state="local_recalibration_required")
    r = array(observation["tool_body_rotation_camera"], (3, 3), "rotation")
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-3) or np.linalg.det(r) < .999:
        raise FullTaskError("Tool rigid-body rotation is not a proper rotation")
    curve = sorted(calibration["tcp_curve"], key=lambda p: p["value"])
    opening = float(observation.get("next_gripper_value", observation["gripper_value"]))
    if len(curve) < 3 or not curve[0]["value"] <= opening <= curve[-1]["value"]:
        return dict(out, state="opening_calibration_required")
    if any(float(p.get("repeatability_rms_m", 1)) > .003 for p in curve):
        return dict(out, state="tcp_measurement_too_noisy")
    values = np.array([p["value"] for p in curve], dtype=float)
    if np.any(np.diff(values) <= 0):
        raise FullTaskError("Opening calibration commands must be distinct")
    offsets = np.array([array(p["offset_body_m"], (3,), "TCP offset") for p in curve])
    offset = np.array([np.interp(opening, values, offsets[:, i]) for i in range(3)])
    tcp = array(observation["tool_body_center_camera_m"], (3,), "tool center") + r @ offset
    up = unit(observation["table_normal_camera_unit"])
    axis = unit(observation["target_axis_camera_unit"]);axis -= up * np.dot(axis, up)
    if np.linalg.norm(axis) < .1:
        raise FullTaskError("Pen axis is inconsistent with the table plane")
    axis /= np.linalg.norm(axis)
    closing = np.cross(up, axis);closing /= np.linalg.norm(closing)
    desired = np.column_stack([closing, np.cross(-up, closing), -up])
    tcp_axes = array(calibration["tcp_rotation_body"], (3, 3), "TCP axes")
    current = r @ tcp_axes
    candidates = [Rotation.from_matrix(target @ current.T).as_rotvec()
                  for target in [desired, desired @ np.diag([-1., -1., 1.])]]
    phi = min(candidates, key=np.linalg.norm)
    height = float(observation.get("target_height_m", .06))
    target = array(observation["target_center_camera_m"], (3,), "target") + height * up
    position = target - tcp
    out.update(tcp_camera_m=tcp.tolist(), target_tcp_camera_m=target.tolist(),
               position_error_camera_m=position.tolist(), position_error_m=float(np.linalg.norm(position)),
               rotation_error_camera_deg=np.degrees(phi).tolist(),
               rotation_error_deg=float(np.degrees(np.linalg.norm(phi))),
               evaluated_gripper_value=opening)
    if height < .035 and not observation.get("table_plane_verified"):
        return dict(out, state="table_height_calibration_required")
    if observation.get("tracking_valid") is not True:
        return dict(out, state="rigid_tool_tracking_required")
    # Jacobian rows: body position (m/degree), body rotation (rad/degree).
    j = array(calibration["body_jacobian_camera_per_joint_degree"], (6, 6), "Jacobian")
    j_tcp = j[:3] - skew(r @ offset) @ j[3:]
    angle = np.linalg.norm(phi);k = skew(phi)
    coefficient = 1. / 12. if angle < 1e-5 else (1. - .5 * angle / np.tan(.5 * angle)) / (angle * angle)
    inverse = np.eye(3) + .5 * k + coefficient * k @ k
    h = np.vstack([-j_tcp, -inverse @ j[3:]])
    error = np.r_[position, phi];weights = np.diag([1., 1., 1., .05, .05, .05])
    a = weights @ h;singular = np.linalg.svd(a, compute_uv=False)
    if singular[-1] < 1e-7:
        return dict(out, state="jacobian_singular_recalibrate")
    damping = max(1e-5, .05 * singular[0])
    delta = -a.T @ np.linalg.solve(a @ a.T + damping * damping * np.eye(6), weights @ error)
    scale = min(1., 2. / max(np.max(np.abs(delta)), 1e-12),
                .01 / max(np.linalg.norm(j_tcp @ delta), 1e-12),
                np.radians(5.) / max(np.linalg.norm(j[3:] @ delta), 1e-12))
    limits = array(calibration["joint_limits_deg"], (6, 2), "joint limits")
    if np.any(limits[:, 0] >= limits[:, 1]) or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise FullTaskError("Invalid joint-limit state")
    for i in range(6):
        margin = limits[i, 1] - q[i] - 1. if delta[i] > 0 else q[i] - limits[i, 0] - 1.
        if abs(delta[i]) > 1e-12:
            scale = min(scale, max(0., margin) / abs(delta[i]))
    delta *= max(0., scale)
    if np.max(np.abs(delta)) < 1e-4 and np.linalg.norm(position) > .005:
        return dict(out, state="base_reposition_or_new_arm_configuration_required")
    out.update(state="joint_step_computed", joint_delta_deg=delta.tolist(),
               target_joint_angles_deg=(q + delta).tolist(),
               predicted_tcp_step_camera_m=(j_tcp @ delta).tolist(),
               predicted_error_before=float(np.linalg.norm(weights @ error)),
               predicted_error_after=float(np.linalg.norm(weights @ (error + h @ delta))),
               chosen_limits={"joint_step_deg": 2., "position_step_m": .01, "rotation_step_deg": 5.})
    return out


def fit_adaptive_body_jacobian(samples, held_out=None):
    """Identify a differential model using actual motion and independent validation."""
    import numpy as np
    if len(samples) < 12:
        raise FullTaskError("Need at least 12 positive/negative joint observations")
    x = np.asarray([p["actual_joint_delta_deg"] for p in samples], dtype=float)
    y = np.asarray([p["body_pose_delta_camera_m_rad"] for p in samples], dtype=float)
    if x.shape != (len(samples), 6) or y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise FullTaskError("Invalid Jacobian observations")
    if np.linalg.matrix_rank(x) != 6:
        raise FullTaskError("Six independent joint directions were not identified")
    matrix = np.linalg.lstsq(x, y, rcond=None)[0].T;validation = []
    for p in held_out or []:
        residual = np.asarray(p["body_pose_delta_camera_m_rad"]) - matrix @ np.asarray(p["actual_joint_delta_deg"])
        validation.append({"position_error_m": float(np.linalg.norm(residual[:3])),
                           "rotation_error_deg": float(np.degrees(np.linalg.norm(residual[3:])))})
    verified = len(validation) >= 2 and all(v["position_error_m"] < .002 and v["rotation_error_deg"] < 1. for v in validation)
    return {"body_jacobian_camera_per_joint_degree": matrix.tolist(), "training_samples": len(samples),
            "held_out_errors": validation, "body_jacobian_verified": verified, "actuator_commands_sent": False}


def plan_adaptive_single_grasp(scan, feedback=None, calibration=None):
    """Use current stereo coordinates; never reuse a taught map parking point."""
    out = {"actuator_commands_sent": False, "state": "vision_unavailable"}
    if not scan.get("success") or not scan.get("common_frame_validated"):
        return dict(out, reason=scan.get("error", "No validated stereo observation"))
    pens = scan.get("analysis", {}).get("pens", [])
    if not pens:
        return dict(out, reason="No complete stereo pen")
    pen = max(pens, key=lambda p: p["center_camera_m"][0])
    out.update(selected_pen=pen, frame=scan["analysis"].get("coordinate_frame"), parking_coordinate_required=False)
    if feedback is None:
        return dict(out, state="tool_pose_and_calibration_required",
                    required=["rigid tool pose", "table plane", "local body Jacobian", "opening-to-TCP curve"])
    if not scan.get("boot_id") or feedback.get("boot_id") != scan["boot_id"]:
        raise FullTaskError("Tool observation and stereo scene belong to different or unknown boots")
    observation = dict(feedback);observation["target_center_camera_m"] = pen["center_camera_m"]
    observation["target_axis_camera_unit"] = pen["axis_camera_unit"]
    result = adaptive_visual_step(observation, calibration or {})
    out.update(result)
    return out


def run_local_visual_approach(config, args):
    """Re-observe after each short turn/advance; stop when a pen is reachable."""
    import time
    import signal
    def interrupt(*_):
        raise KeyboardInterrupt("Local approach interrupted")
    old_handlers={sig:signal.signal(sig,interrupt) for sig in [signal.SIGINT,signal.SIGTERM]}
    import numpy as np
    camera_path = Path(__file__).parents[2] / "robotac_camera" / "scripts" / "pen_yolo.py"
    camera = _load_python_module(camera_path, "robotac_local_approach_camera")
    stereo = camera._load_sibling_module("stereo_calibrate.py", "robotac_local_approach_stereo")
    detect = camera._load_sibling_module("pen_detect.py", "robotac_local_approach_geometry")
    import cv2
    from pymycobot import Mercury
    folder = Path(args.record_dir);folder.mkdir(parents=True, exist_ok=False)
    progress = {"state": "preflight", "iterations": [], "base_moves": [],
                "commanded_advance_m": 0., "commanded_turn_rad": 0.,
                "arm_commands_sent": False, "gripper_commands_sent": False}
    def save():
        (folder / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2))
    save()
    arm = Mercury("/dev/right_arm")
    def read(method):
        for _ in range(3):
            value=method()
            if value is not None:return value
            time.sleep(.05)
        raise FullTaskError("Arm feedback unavailable")
    try:
        q = read(arm.get_angles)
        expected = config["safe_angles_deg"]["right"]
        if read(arm.is_power_on) != 1 or not isinstance(q, list) or len(q) != 6 or max(abs(a-b) for a,b in zip(q,expected)) > 1.:
            raise FullTaskError("Right arm must be parked before local base approach")
        if read(arm.is_moving)!=0 or read(arm.get_error_information) not in [0,[0]]:
            raise FullTaskError("Arm must be stationary without errors")
        head = [read(lambda:arm.get_angle(11)),read(lambda:arm.get_angle(12))]
        if any(v is None for v in head) or abs(head[0]+32) > .5 or abs(head[1]) > .5:
            raise FullTaskError("Center head pose is required for local approach")
        calibration = stereo.load_calibration(Path(args.calibration or config["scanner"]["calibration"]))
        detector = camera.YoloObbDetector(Path(args.model or config["scanner"]["model"]))
        progress["state"] = "warming_detector";save()
        detector.warmup(calibration, imgsz=960, device="0", cv2_module=cv2)
        stream = stereo.PersistentArgusPair(width=int(calibration["image_width"]),height=int(calibration["image_height"]))
        stream.start()
        desired = np.array([.1031129,.0198338,.4381955])
        desired_bearing = math.atan2(desired[0],desired[2])
        k = np.asarray(calibration["K1"])
        try:
            for iteration in range(12):
                tracker = detect.StablePenTracker(required_frames=3,max_center_shift_m=.015)
                stable=[];semantics=[];coarse_track=[]
                for frame_index in range(4):
                    left,right=stream.read_pair()
                    analysis=camera._analyse_frames(left,right,calibration,detector,.35,.55,960,"0",.25,1.20,.08,.22,cv2,detect)
                    raw_pens=analysis["pens"]
                    selected=min(raw_pens,key=lambda p:np.linalg.norm(np.asarray(p["center_camera_m"])-desired)) if raw_pens else None
                    stable=tracker.update([selected] if selected else [])
                    coarse=analysis.get("coarse_stereo_centers",[])
                    if coarse:
                        coarse_pen=min(coarse,key=lambda p:np.linalg.norm(np.asarray(p["center_camera_m"])-desired))
                        if coarse_track and np.linalg.norm(np.asarray(coarse_pen["center_camera_m"])-np.asarray(coarse_track[-1]["center_camera_m"]))>.04:
                            coarse_track=[]
                        coarse_track.append(coarse_pen)
                    else:coarse_track=[]
                    semantics=analysis.get("semantic_boxes_left",[])
                    if stable or len(coarse_track)>=3:break
                    time.sleep(.15)
                cv2.imwrite(str(folder/("left_%02d.jpg"%iteration)),left)
                cv2.imwrite(str(folder/("right_%02d.jpg"%iteration)),right)
                row={"iteration":iteration,"stable_pens":stable,"semantic_boxes_left":semantics,
                     "geometry":{k:analysis.get(k) for k in ["left_candidate_count","right_candidate_count","matched_pair_count","rejected_matches"]}}
                progress["iterations"].append(row)
                pen=min(stable,key=lambda p:np.linalg.norm(np.asarray(p["center_camera_m"])-desired)) if stable else None
                if pen is None and len(coarse_track)>=3:
                    pen=dict(coarse_track[-1]);pen["center_camera_m"]=np.median([p["center_camera_m"] for p in coarse_track[-3:]],axis=0).tolist()
                row["coarse_stereo_centers"]=analysis.get("coarse_stereo_centers",[])
                bearing=None
                if pen:
                    point=np.asarray(pen["center_camera_m"])
                    row["selected_pen"]=pen
                    bearing=math.atan2(point[0],point[2])
                    if .04<=point[0]<=.18 and .32<=point[2]<=.58:
                        progress.update(state="target_in_working_region",selected_pen=pen,grasp_geometry_verified=bool(stable))
                        save();break
                    if point[2]<.32:
                        progress["state"]="too_close_requires_reposition";save();break
                else:
                    candidates=[]
                    for item in semantics:
                        x1,y1,x2,y2=item["box"]
                        if item["confidence"]<.35 or min(x1,y1)<4 or x2>left.shape[1]-4 or y2>left.shape[0]-4:
                            continue
                        if max(x2-x1,y2-y1)<25:continue
                        pixel=(x1+x2)/2
                        angle=math.atan2(pixel-k[0,2],k[0,0])
                        candidates.append((abs(angle-desired_bearing),angle,item))
                    if candidates:
                        _,bearing,selected=min(candidates,key=lambda p:p[0]);row["coarse_target"]=selected
                if bearing is None:
                    progress["state"]="no_complete_target_for_local_approach";save();break
                yaw_error=math.remainder(bearing-desired_bearing,2*math.pi)
                row["bearing_error_deg"]=math.degrees(yaw_error)
                command=[sys.executable,str(args.motion_script),"--min-range","0.33",
                         "--footprint-config",str(args.footprint_config),"--execute",
                         "--label","visual_approach_"+folder.name+"_%02d"%iteration]
                if abs(yaw_error)>math.radians(2):
                    amount=min(math.radians(7.9),abs(yaw_error))
                    if progress["commanded_turn_rad"]+amount>math.radians(35):
                        progress["state"]="local_turn_budget_reached";save();break
                    speed=-math.copysign(.20,yaw_error);duration=amount/.20
                    # Motor startup is handled by repeated visual observations, never by an open-loop long pulse.
                    if duration<.25:duration=.25
                    command+=["--wz",str(speed),"--seconds",str(duration)]
                    progress["commanded_turn_rad"]+=abs(speed)*duration
                else:
                    if progress["commanded_advance_m"]+.048>.20:
                        progress["state"]="local_advance_budget_reached";save();break
                    command+=["--vx","0.08","--seconds","0.60"]
                    progress["commanded_advance_m"]+=.048
                progress["state"]="short_base_move";row["command"]=command;save()
                child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
                progress["active_motion_pid"]=child.pid;save()
                try:
                    stdout,stderr=child.communicate(timeout=20)
                except BaseException:
                    child.send_signal(signal.SIGINT)
                    try:child.communicate(timeout=4)
                    except subprocess.TimeoutExpired:
                        child.terminate();child.wait(timeout=3)
                    raise
                finally:
                    progress.pop("active_motion_pid",None)
                event={"iteration":iteration,"exit_code":child.returncode,"stdout":stdout,"stderr":stderr}
                progress["base_moves"].append(event)
                if child.returncode:
                    progress["state"]="base_move_stopped";save();break
                progress["state"]="observing_after_stop";save();time.sleep(.3)
            else:
                progress["state"]="local_iteration_budget_reached"
        finally:
            stream.close()
    except BaseException as exc:
        progress.update(state="failed",error=repr(exc))
    finally:
        progress["finished_utc"]=datetime.now(timezone.utc).isoformat();save()
        for sig,handler in old_handlers.items():signal.signal(sig,handler)
        # Do not open the gripper, reset joints or disable holding torque.
    return progress


def run_single_grid_grasp(config, args):
    """Measured nine-point joint interpolation, with stereo and motor receipts."""
    import time
    import signal
    import numpy as np
    import cv2
    from pymycobot import Mercury
    camera_path = Path(__file__).parents[2] / "robotac_camera/scripts/pen_yolo.py"
    vision = _load_python_module(camera_path, "single_grid_vision")
    stereo = vision._load_sibling_module("stereo_calibrate.py", "single_grid_stereo")
    geometry = vision._load_sibling_module("pen_detect.py", "single_grid_geometry")
    dynamic = _load_python_module(Path(__file__).with_name("dynamic_pen_pick.py"), "single_grid_dynamic")
    grid = dynamic.validate_grid(_yaml_module().safe_load(args.grid.read_text()), require_complete=True)
    if not 1 <= args.joint_speed <= 100:
        raise FullTaskError("Joint speed must be between 1 and 100")
    grid["motion"]["speed"] = args.joint_speed
    if grid["arm"] != args.arm:
        raise FullTaskError("Selected arm and measured grid do not match")
    normal_sign = 1 if grid["lift_direction"] == "positive" else -1
    side_sign = 1 if args.arm == "right" else -1
    shared_dual = _load_python_module(Path(__file__).with_name("dual_pen_pick.py"), "single_shared_dual")
    dual_config = _yaml_module().safe_load((Path(__file__).parent.parent / "config/dual_pen_pick.yaml").read_text())
    handeye = _yaml_module().safe_load(args.handeye.read_text())
    matrix = np.asarray(handeye["camera_to_arm_target"], dtype=float)
    folder = args.record_dir
    folder.mkdir(parents=True, exist_ok=args.phase != "hover")
    out = {"state": "initializing", "phase": args.phase, "arm": args.arm, "steps": [], "frames": [],
           "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
           "started_utc": datetime.now(timezone.utc).isoformat(),
           "holding_verified": False, "base_commands_sent": False,
           "solver": "measured_nine_point_barycentric_joint_interpolation", "joint_speed": grid["motion"]["speed"]}
    base = None
    def save():
        if base is not None and base.samples:
            out["base_monitor"] = base.summary()
        (folder / ("progress_" + args.phase + ".json")).write_text(json.dumps(out, indent=2))
    save()
    def interrupt(*_):
        raise KeyboardInterrupt("single-grasp interrupted")
    previous_handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    monitor = _load_python_module(args.model.parent.parent / "control_scripts/passive_base_monitor.py", "single_grasp_base_monitor")
    base = monitor.PassiveBaseMonitor()
    def check_base():
        base.check()
    arm = None
    stream = None
    try:
        base.__enter__()
        check_base()
        arm = Mercury("/dev/"+args.arm+"_arm")
        if arm.is_power_on() != 1:
            raise FullTaskError("Selected arm is not powered")
        runtime_limits = dynamic._runtime_joint_limits(arm)
        feedback = dynamic._safe_feedback(arm)
        head_arm = arm if args.arm=="right" else Mercury("/dev/right_arm")
        j11,j12 = head_arm.get_angle(11),head_arm.get_angle(12)
        if head_arm is not arm:
            head_arm.close()
        if j11 is None or j12 is None or abs(j11+32)>.5 or abs(j12)>.5:
            raise FullTaskError("Head is outside the calibrated center view")
        out["initial_feedback"] = feedback
        out["head_deg"] = [j11,j12]
        calibration = stereo.load_calibration(args.calibration)
        stream = stereo.PersistentArgusPair(width=640,height=480,startup_timeout=10)
        if args.phase == "hover":
            out["state"]="warming_detector"
            save()
            detector = vision.YoloObbDetector(args.model)
            detector.detect(np.zeros((480,640,3),np.uint8),confidence=.35,iou=.55,imgsz=960,device="0")
            stream.start()
            warmup_until=time.monotonic()+2.0
            while time.monotonic()<warmup_until:
                stream.read_pair(timeout=4)
            out["state"]="observing_pen"
            save()
            tracker = geometry.StablePenTracker(required_frames=3,max_center_shift_m=.015)
            stable = []
            for index in range(8):
                check_base()
                left,right = stream.read_pair(timeout=4)
                analysis = vision._analyse_frames(left,right,calibration,detector,.35,.55,960,"0",
                                                   .25,1.2,.08,.22,cv2,geometry)
                eligible = [p for p in analysis["pens"] if p["center_camera_m"][0]*side_sign > 0]
                selected = [max(eligible, key=lambda p:p["center_camera_m"][0]*side_sign)] if eligible else []
                stable = tracker.update(selected)
                out["frames"].append({"raw_pens":len(analysis["pens"]),"stable_pens":len(stable),"analysis":analysis,"streak":tracker.current_streak})
                cv2.imwrite(str(folder/("left_%02d.jpg"%index)),left)
                cv2.imwrite(str(folder/("right_%02d.jpg"%index)),right)
                save()
                if stable:
                    break
            if not stable:
                raise FullTaskError("No stable complete stereo pen")
            pen = dict(max(stable,key=lambda p:p["center_camera_m"][0]))
            window = [max([p for p in frame["analysis"]["pens"] if p["center_camera_m"][0]*side_sign>0],key=lambda p:p["center_camera_m"][0]*side_sign)
                      for frame in out["frames"][-3:]]
            positions = np.asarray([item["center_camera_m"] for item in window])
            pen["center_camera_m"] = np.median(positions,axis=0).tolist()
            pen["observed_center_spread_m"] = np.ptp(positions,axis=0).tolist()
            reference_axis = np.asarray(pen["axis_camera_unit"])
            axes = np.asarray([np.asarray(item["axis_camera_unit"])*(1 if np.dot(item["axis_camera_unit"],reference_axis)>=0 else -1) for item in window])
            axis = np.median(axes,axis=0)
            pen["axis_camera_unit"] = (axis/np.linalg.norm(axis)).tolist()
            planning_point = np.asarray(pen["center_camera_m"],dtype=float).copy()
            offset = dual_config["arms"][args.arm]["target_offset_common_xz_m"]
            planning_point[[0,2]] += np.asarray(offset)
            target = matrix[:3,:3] @ planning_point + matrix[:3,3]
            out.update(state="solving_joint_plan", selected_pen=pen, target_arm_m=target.tolist())
            save()
            triangle,weights = dynamic.locate_triangle([float(target[0]),float(target[2])],grid)
            grasp = dynamic.interpolate_waypoint("grasp",triangle,weights,grid)
            hover = dynamic.interpolate_waypoint("lift",triangle,weights,grid)
            normal_mm = hover["sample_coords_mm_deg"][1]-grasp["sample_coords_mm_deg"][1]
            if abs(normal_mm) < 30:
                raise FullTaskError("Taught vertical approach has insufficient clearance")
            expected_table_y = sum(weight*grid["nodes"][name]["visual_target_arm_m"][1]
                                   for name,weight in zip(triangle,weights))
            height_shift_mm = (float(target[1])-expected_table_y)*1000
            if abs(height_shift_mm)>35:
                raise FullTaskError("Measured table height is outside this grid's local adjustment")
            vertical_q = np.asarray(hover["angles_deg"])-np.asarray(grasp["angles_deg"])
            for pose in (grasp,hover):
                pose["angles_deg"]=(np.asarray(pose["angles_deg"])+vertical_q*height_shift_mm/normal_mm).tolist()
                pose["sample_coords_mm_deg"][1] += height_shift_mm
            hover=dynamic._waypoint_along_grasp_path(hover,grasp,-grid["post_grasp_lift_extension_fraction"],"hover")
            normal_mm=hover["sample_coords_mm_deg"][1]-grasp["sample_coords_mm_deg"][1]
            package={"joint_limits_deg":grid["joint_limits_deg"],"joint_waypoints":{
                "safe_transfer":grid["safe_transfer"],"hover":hover,"grasp":grasp,
                "lift":hover,"taught_grasp":grasp,"taught_lift":hover}}
            corrected=shared_dual.apply_j6_correction(package,pen["axis_camera_unit"],
                dual_config["arms"][args.arm],dual_config["motion"])
            hover=corrected["plan"]["joint_waypoints"]["hover"]
            grasp=corrected["plan"]["joint_waypoints"]["grasp"]
            plan={"planning_point_camera_m":planning_point.tolist(),"j6_correction_deg":corrected["j6_correction_deg"],"pen":pen,"target_arm_m":target.tolist(),"triangle":triangle,"weights":weights,
                  "hover":hover,"grasp":grasp,"safe_transfer":grid["safe_transfer"],
                  "table_height_shift_mm":height_shift_mm,"normal_path_mm":normal_mm,
                  "boot_id":out["boot_id"],"captured_utc":datetime.now(timezone.utc).isoformat(),
                  "axis_policy":"existing configured common-xz wrist correction"}
            (folder/"plan.json").write_text(json.dumps(plan,indent=2))
        else:
            stream.start()
            plan=json.loads((folder/"plan.json").read_text())
            if plan["boot_id"]!=out["boot_id"]:
                raise FullTaskError("Plan belongs to another boot")
            if (datetime.now(timezone.utc)-datetime.fromisoformat(plan.get("placement_reference_utc",plan["captured_utc"]) if args.phase=="place" else plan["captured_utc"])).total_seconds()>dual_config["records"]["scan_max_age_s"]:
                raise FullTaskError("Grasp plan expired; observe again")
        out["plan"]=plan
        def picture(label):
            left,right=stream.read_pair(timeout=4)
            cv2.imwrite(str(folder/(label+"_left.jpg")),left)
            cv2.imwrite(str(folder/(label+"_right.jpg")),right)
            cv2.imwrite(str(folder/(label+"_stereo.jpg")),np.hstack([left,right]))
            out["steps"].append({"stage":label,"feedback":dynamic._safe_feedback(arm),
                                 "captured_utc":datetime.now(timezone.utc).isoformat()})
            save()
        def move(label,target):
            initial=dynamic._safe_feedback(arm)["angles_deg"]
            count=max(1,int(math.ceil(max(abs(a-b) for a,b in zip(initial,target))/3)))
            out["state"]=label
            save()
            for index in range(1,count+1):
                check_base()
                q=[a+(b-a)*index/count for a,b in zip(initial,target)]
                point={"resolved":True,"angles_deg":q}
                feedback=dynamic._move_dynamic_waypoint(arm,point,grid,label,runtime_limits=runtime_limits)
                out["steps"].append({"stage":label,"index":index,"of":count,"feedback":feedback})
                save()
        if args.phase=="hover":
            move("safe_transfer",plan["safe_transfer"]["angles_deg"])
            move("hover",plan["hover"]["angles_deg"])
            picture("hover_closed")
            for value in (100,40):
                check_base()
                arm.set_gripper_mode(grid["gripper"]["mode"])
                arm.set_gripper_value(value,10)
                time.sleep(1.5)
                picture("hover_open%d"%value)
            out["state"]="hover_observed"
        elif args.phase=="align":
            move("configured_pose_alignment",plan["hover"]["angles_deg"])
            picture("aligned_open40")
            out["state"]="aligned_hover_observed"
        elif args.phase=="servo":
            plan.setdefault("lift",plan["hover"])
            seeds=plan["tip_tracking"]
            def project(points,index):
                local=np.asarray(points) if index==1 else np.asarray(points)@np.asarray(calibration["R"]).T+np.asarray(calibration["T"]).reshape(3)
                return cv2.projectPoints(local.reshape(-1,1,3),np.zeros(3),np.zeros(3),
                    np.asarray(calibration["K"+str(index)]),np.asarray(calibration["D"+str(index)]))[0].reshape(-1,2).tolist()
            warmup_until=time.monotonic()+2
            while time.monotonic()<warmup_until:
                stream.read_pair(timeout=4)
            out["servo_observations"]=[]
            for iteration in range(12):
                check_base()
                left,right=stream.read_pair(timeout=4)
                observed=vision.observe_gripper_tips(left,right,calibration,seeds["left_pixels"],seeds["right_pixels"],cv2)
                delta=matrix[:3,:3]@(np.asarray(observed["tip_midpoint_camera_m"])-plan["pen"]["center_camera_m"])
                delta[1]*=normal_sign
                observed["delta_arm_xyz_m_to_pen"]=delta.tolist()
                out["servo_observations"].append(observed)
                cv2.imwrite(str(folder/("servo_%02d_left.jpg"%iteration)),left)
                cv2.imwrite(str(folder/("servo_%02d_right.jpg"%iteration)),right)
                cv2.imwrite(str(folder/("servo_%02d_stereo.jpg"%iteration)),np.hstack([left,right]))
                out["state"]="visual_servo"
                save()
                planar=float(np.linalg.norm(delta[[0,2]]))
                clearance=float(plan.get("servo_clearance_m",.002))
                if planar<.006 and abs(delta[1]-clearance)<.003:
                    plan["tip_tracking"]=observed
                    out["state"]="pregrasp_visually_aligned"
                    break
                desired=max(clearance,.015) if planar>.012 else clearance
                horizontal=-.6*delta[[0,2]]
                if np.linalg.norm(horizontal)>.01:
                    horizontal*=.01/np.linalg.norm(horizontal)
                vertical=float(np.clip(desired-delta[1],-.004 if delta[1]<.012 else -.015,.01))
                target=np.asarray(plan["target_arm_m"]).copy()
                target[[0,2]]+=horizontal
                triangle,weights=dynamic.locate_triangle([float(target[0]),float(target[2])],grid)
                hover=dynamic.interpolate_waypoint("lift",triangle,weights,grid)
                grasp=dynamic.interpolate_waypoint("grasp",triangle,weights,grid)
                normal=hover["sample_coords_mm_deg"][1]-grasp["sample_coords_mm_deg"][1]
                vertical_q=np.asarray(hover["angles_deg"])-np.asarray(grasp["angles_deg"])
                shift=plan["hover"]["sample_coords_mm_deg"][1]+normal_sign*vertical*1000-hover["sample_coords_mm_deg"][1]
                hover["angles_deg"]=(np.asarray(hover["angles_deg"])+vertical_q*shift/normal).tolist()
                hover["sample_coords_mm_deg"][1]+=shift
                corrected=shared_dual.apply_j6_correction({"joint_limits_deg":grid["joint_limits_deg"],
                    "joint_waypoints":{"safe_transfer":grid["safe_transfer"],"hover":hover,"grasp":grasp,
                    "lift":hover,"taught_grasp":grasp,"taught_lift":hover}},
                    plan["pen"]["axis_camera_unit"],dual_config["arms"][args.arm],dual_config["motion"])
                next_hover=corrected["plan"]["joint_waypoints"]["hover"]
                move("visual_servo_%02d"%iteration,next_hover["angles_deg"])
                expected=np.asarray(observed["tips_camera_m"])+matrix[:3,:3].T@np.asarray([horizontal[0],normal_sign*vertical,horizontal[1]])
                seeds={"left_pixels":project(expected,1),"right_pixels":project(expected,2)}
                plan.update(target_arm_m=target.tolist(),hover=next_hover,tip_tracking=seeds)
                (folder/"plan.json").write_text(json.dumps(plan,indent=2))
            else:
                out["state"]="visual_servo_iteration_limit"
            (folder/"plan.json").write_text(json.dumps(plan,indent=2))
            picture("servo_result")
        elif args.phase=="place":
            move("place_closed",plan["place_angles_deg"])
            for item in plan["release_sequence"]:
                move("release_pose_%d"%item["value"],item["angles_deg"])
                arm.set_gripper_value(item["value"],10)
                time.sleep(.8)
                picture("released_%d"%item["value"])
            move("retreat_after_place",plan["lift"]["angles_deg"])
            picture("placed_and_retreated")
            out["state"]="place_completed_visual_verification_required"
        else:
            before=dynamic._safe_feedback(arm)["angles_deg"]
            if max(abs(a-b) for a,b in zip(before,plan["hover"]["angles_deg"]))>1:
                raise FullTaskError("Arm is no longer at the observed hover pose")
            fraction=args.depth_fraction
            if not 0 <= fraction <= 1:
                raise FullTaskError("Depth fraction must be between zero and one")
            target=[a+(b-a)*fraction for a,b in zip(plan["hover"]["angles_deg"],plan["grasp"]["angles_deg"])]
            picture("before_descent")
            move("descend",target)
            picture("before_closure")
            seeds=plan.get("tip_tracking")
            out["closure_tcp_observations"]=[]
            for value in (30,20,15,10,1):
                check_base()
                arm.set_gripper_value(value,10)
                time.sleep(1)
                picture("closure_%d"%value)
                if seeds is not None and value>=20:
                    try:
                        left,right=stream.read_pair(timeout=4)
                        measured=vision.observe_gripper_tips(left,right,calibration,seeds["left_pixels"],seeds["right_pixels"],cv2)
                        height=normal_sign*float((matrix[:3,:3]@(np.asarray(measured["tip_midpoint_camera_m"])-plan["pen"]["center_camera_m"]))[1])
                        down=float(np.clip(height-plan.get("servo_clearance_m",.002),0,.006))
                        measured.update(gripper_value=value,clearance_m=height,downward_compensation_m=down)
                        out["closure_tcp_observations"].append(measured)
                        seeds=measured
                        if down>.001:
                            normal=plan["hover"]["sample_coords_mm_deg"][1]-plan["grasp"]["sample_coords_mm_deg"][1]
                            direction=(np.asarray(plan["hover"]["angles_deg"])-np.asarray(plan["grasp"]["angles_deg"]))/normal
                            target=(np.asarray(dynamic._safe_feedback(arm)["angles_deg"])-direction*(down*1000*normal_sign)).tolist()
                            move("close_tcp_compensation_%d"%value,target)
                            picture("closure_compensated_%d"%value)
                    except ValueError as exc:
                        out["closure_tcp_observations"].append({"gripper_value":value,"tracking_unavailable":str(exc)})
                        save()
            move("lift",plan.get("lift",plan["hover"])["angles_deg"])
            picture("lift_result")
            out["state"]="attempt_completed_visual_verification_required"
    except BaseException as exc:
        out.update(state="failed",error=repr(exc))
        if arm is not None:
            dynamic._stop_best_effort(arm)
    finally:
        if stream is not None:
            stream.close()
        if arm is not None:
            out["final_feedback"]=dynamic._safe_feedback(arm)
            dynamic._stop_best_effort(arm)
            arm.close()
        base.__exit__(None, None, None)
        out["finished_utc"]=datetime.now(timezone.utc).isoformat()
        save()
        for sig,handler in previous_handlers.items():
            signal.signal(sig,handler)
    return out



def _fast_grid_grasp(pen, grid, matrix, dual_config, dynamic, dual):
    """Reuse the measured grid, height adjustment and existing wrist policy."""
    import numpy as np
    point = np.asarray(pen["center_camera_m"], dtype=float).copy()
    point[[0, 2]] += dual_config["arms"]["right"]["target_offset_common_xz_m"]
    target = matrix[:3, :3] @ point + matrix[:3, 3]
    triangle, weights = dynamic.locate_triangle(target[[0, 2]].tolist(), grid)
    grasp = dynamic.interpolate_waypoint("grasp", triangle, weights, grid)
    lift = dynamic.interpolate_waypoint("lift", triangle, weights, grid)
    normal = lift["sample_coords_mm_deg"][1] - grasp["sample_coords_mm_deg"][1]
    if normal < 30:
        raise FullTaskError("Right-arm taught lift does not provide positive clearance")
    table_y = sum(w * grid["nodes"][name]["visual_target_arm_m"][1]
                  for name, w in zip(triangle, weights))
    shift = (float(target[1]) - table_y) * 1000
    if abs(shift) > 35:
        raise FullTaskError("Table outside measured grid height adjustment")
    direction = np.asarray(lift["angles_deg"]) - grasp["angles_deg"]
    for pose in (grasp, lift):
        pose["angles_deg"] = (np.asarray(pose["angles_deg"]) + direction * shift / normal).tolist()
        pose["sample_coords_mm_deg"][1] += shift
    high = dynamic._waypoint_along_grasp_path(
        lift, grasp, -grid["post_grasp_lift_extension_fraction"], "hover")
    corrected = dual.apply_j6_correction({"joint_limits_deg": grid["joint_limits_deg"],
        "joint_waypoints": {"safe_transfer": grid["safe_transfer"], "hover": high,
                           "grasp": grasp, "lift": high,
                           "taught_grasp": grasp, "taught_lift": high}},
        pen["axis_camera_unit"], dual_config["arms"]["right"], dual_config["motion"])
    waypoints = corrected["plan"]["joint_waypoints"]
    return {"target_arm_m": target.tolist(), "grasp": waypoints["grasp"],
            "hover": waypoints["hover"], "j6_correction_deg": corrected["j6_correction_deg"]}


def plan_fast_screw_grasp(pen, profile, grid, matrix, dynamic):
    """Use measured joint axes and gripping TCP throughout the reachable workspace."""
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    reference = np.asarray(profile["reference_angles_deg"])
    home = np.asarray(profile["home_transform"])
    bridge = np.asarray(profile["sdk_to_arm_rotation"])
    translation = np.asarray(profile["sdk_to_arm_translation_m"])
    tcp = np.asarray(profile["tcp_local_m"])
    bounds = np.asarray(profile["inverse_bounds_deg"])
    terms = []
    for raw in profile["screw_matrices"]:
        a = np.asarray(raw)
        w = a[:3, :3]
        rate = np.linalg.norm([w[2, 1], w[0, 2], w[1, 0]])
        terms.append((w, w @ w, a[:3, 3], rate))

    def forward(q):
        transform = np.eye(4)
        for theta, (w, w2, v, rate) in zip(np.radians(q - reference), terms):
            angle = rate * theta
            one = (1 - math.cos(angle)) / rate ** 2
            part = np.eye(4)
            part[:3, :3] += math.sin(angle) / rate * w + one * w2
            part[:3, 3] = (theta * np.eye(3) + one * w +
                            (angle - math.sin(angle)) / rate ** 3 * w2) @ v
            transform = transform @ part
        transform = transform @ home
        point = bridge @ (transform[:3, 3] + transform[:3, :3] @ tcp) + translation
        return point, transform[:3, :3]

    center = np.asarray(pen["center_camera_m"], dtype=float)
    point = matrix[:3, :3] @ center + matrix[:3, 3]
    normal = bridge @ np.asarray([0., 1., 0.])
    axis = matrix[:3, :3] @ np.asarray(pen["axis_camera_unit"])
    axis -= normal * float(axis @ normal)
    if np.linalg.norm(axis) < .5:
        raise FullTaskError("Current pen does not lie along the table plane")
    axis /= np.linalg.norm(axis)
    jaw = np.cross(normal, axis)
    local_jaw = np.asarray(profile["opening_axis_tool"])
    local_jaw /= np.linalg.norm(local_jaw)
    if jaw @ (bridge @ home[:3, :3] @ local_jaw) < 0:
        jaw = -jaw
    local_up = home[:3, :3].T @ bridge.T @ normal
    local_up -= local_jaw * float(local_jaw @ local_up)
    local_up /= np.linalg.norm(local_up)
    local_basis = np.column_stack([local_jaw, local_up, np.cross(local_jaw, local_up)])
    world_basis = np.column_stack([jaw, normal, np.cross(jaw, normal)])
    orientation = bridge.T @ world_basis @ local_basis.T
    contact = point + profile["grasp_clearance_m"] * normal
    closure_local = (bridge @ home[:3, :3]).T @ np.asarray(profile["closure_offset_arm_m"])
    closure = bridge @ orientation @ closure_local
    fits = {}

    def solve(label, position, seed, free_pitch=False):
        def error(q):
            actual, rotation = forward(q)
            angular = Rotation.from_matrix(rotation @ orientation.T).as_rotvec()
            if free_pitch:
                actual_jaw = bridge @ rotation @ local_jaw
                return np.r_[(actual - position) * 1000, (actual_jaw - jaw) * 100, angular * .3]
            return np.r_[(actual - position) * 1000, angular * 100]
        tick = __import__("time").monotonic()
        result = least_squares(error, np.clip(seed, bounds[:, 0] + 1e-6, bounds[:, 1] - 1e-6),
                               bounds=(bounds[:, 0], bounds[:, 1]), max_nfev=45,
                               ftol=1e-8, xtol=1e-8, gtol=1e-8)
        residual = error(result.x)
        pe = float(np.linalg.norm(residual[:3]))
        if free_pitch:
            actual_jaw = bridge @ forward(result.x)[1] @ local_jaw
            ae = float(np.degrees(math.acos(float(np.clip(actual_jaw @ jaw, -1, 1)))))
        else:
            ae = float(np.degrees(np.linalg.norm(residual[3:]) / 100))
        if result.status < 0 or pe > 1 or ae > 1:
            raise FullTaskError("Pen outside right-arm inverse reach: %.2f mm, %.2f deg" % (pe, ae))
        dynamic._require_within_limits(result.x.tolist(), grid["joint_limits_deg"], label)
        fits[label] = {"position_residual_mm": pe, "rotation_residual_deg": ae,
                       "solve_s": __import__("time").monotonic() - tick,
                       "optimizer_status": int(result.status), "function_evaluations": int(result.nfev),
                       "orientation_constraint": "horizontal_jaw_axis" if free_pitch else "full_pose"}
        return result.x

    fixed_seed = profile.get("fixed_orientation_angles_deg")
    if fixed_seed is None:
        grasp = solve("grasp_open", contact, reference, free_pitch=True)
    else:
        fixed_seed = np.asarray(fixed_seed, dtype=float)
        orientation = forward(fixed_seed)[1]
        grasp = solve("grasp_open", contact, fixed_seed, free_pitch=False)
    orientation = forward(grasp)[1]
    if float((bridge @ orientation[:, 2]) @ normal) > -.35:
        raise FullTaskError("Gripper approach does not point sufficiently downward")
    closure = bridge @ orientation @ closure_local
    closed = solve("grasp_closed", contact - closure, grasp)
    hover = solve("hover", contact + normal * .075, grasp)
    approach = solve("approach", contact + normal * .015, grasp)
    lift = solve("lift", contact - closure + normal * .055, closed)
    targets = {"safe_transfer": grid["safe_transfer"]["angles_deg"], "hover": hover.tolist(),
               "approach": approach.tolist(), "grasp_open": grasp.tolist(),
               "grasp_closed": closed.tolist(), "lift": lift.tolist()}
    # Check the actual interpolated approach/lift rather than assuming joint interpolation is vertical.
    for label, a, b in (("approach", hover, approach), ("descent", approach, grasp),
                         ("lift", closed, lift)):
        for fraction in np.linspace(0, 1, 13):
            physical, _ = forward(a + (b - a) * fraction)
            clearance = float((physical - point) @ normal)
            if label == "lift":
                clearance += float(closure @ normal)
            if clearance < -.001:
                raise FullTaskError("Interpolated " + label + " falls below the target plane")
    return {"pen": pen, "calibration_kind": profile["kind"], "targets": targets,
            "inverse_fits": fits, "target_gripping_point_arm_m": contact.tolist(),
            "table_normal_arm": normal.tolist(), "live_fingertip_matching": False,
            "physical_grasp_validated": False}


def plan_fast_local_grasp(pen, profile, grid, matrix, dual_config, dynamic, dual):
    """Invert the measured local gripping-point map without live tip observations."""
    import numpy as np
    from scipy.optimize import least_squares
    if profile.get("kind") == "screw_tcp_v1":
        return plan_fast_screw_grasp(pen, profile, grid, matrix, dynamic)
    if profile.get("kind") != "local_tip_map_v1" or not profile.get("validation", {}).get("accepted"):
        raise FullTaskError("A validated gripping-point map is required; two-anchor joint bias failed repeatability")
    center = np.asarray(pen["center_camera_m"], dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise FullTaskError("Invalid current pen position")
    raw = _fast_grid_grasp(pen, grid, matrix, dual_config, dynamic, dual)
    target = matrix[:3, :3] @ center + matrix[:3, 3]
    if abs(float(target[1]) - profile["table_y_m"]) > profile["table_normal_tolerance_m"]:
        raise FullTaskError("Table height differs from gripping-point calibration")
    target[1] += profile["grasp_clearance_m"]
    axis = matrix[:3, :3] @ np.asarray(pen["axis_camera_unit"], dtype=float)
    desired_angle = math.atan2(float(axis[2]), float(axis[0])) + math.pi / 2
    reference_angle = profile["opening_angle_reference_rad"]
    desired_angle = reference_angle + (desired_angle - reference_angle + math.pi / 2) % math.pi - math.pi / 2
    reference = np.asarray(profile["joint_reference_deg"], dtype=float)
    indices = profile["joint_indices"]
    scales = np.asarray(profile["joint_scales_deg"], dtype=float)
    coefficients = np.asarray(profile["coefficients"], dtype=float)
    bounds = np.asarray(profile["inverse_bounds_deg"], dtype=float)
    seed = reference[indices].copy()
    seed[-1] = raw["grasp"]["angles_deg"][5]
    seed = np.clip(seed, bounds[:, 0] + 1e-6, bounds[:, 1] - 1e-6)

    def predict(values):
        x = (values - reference[indices]) / scales
        features = np.r_[1., x, [x[i] * x[j] for i in range(4) for j in range(i, 4)]]
        return features @ coefficients

    def solve(position, guess):
        desired = np.r_[position, desired_angle]
        def error(values):
            return (predict(values) - desired) * [1000., 1000., 1000., 50.]
        result = least_squares(error, guess, bounds=(bounds[:, 0], bounds[:, 1]),
                               max_nfev=40, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        predicted = predict(result.x)
        position_error = float(np.linalg.norm(predicted[:3] - position))
        angle_error = float(abs(predicted[3] - desired_angle))
        if not result.success or position_error > .001 or angle_error > math.radians(2):
            raise FullTaskError("Current pen outside calibrated inverse coverage: %.2f mm, %.2f deg" %
                                (position_error * 1000, math.degrees(angle_error)))
        q = reference.copy()
        q[indices] = result.x
        return q, {"position_residual_mm": position_error * 1000,
                   "opening_angle_residual_deg": math.degrees(angle_error),
                   "function_evaluations": result.nfev}

    grasp, open_fit = solve(target, seed)
    closed_offset = np.asarray(profile["closure_offset_arm_m"], dtype=float)
    closed, closed_fit = solve(target - closed_offset, grasp[indices])
    vertical = np.asarray(raw["hover"]["angles_deg"]) - raw["grasp"]["angles_deg"]
    targets = {"safe_transfer": grid["safe_transfer"]["angles_deg"],
               "hover": (grasp + vertical).tolist(),
               "approach": (grasp + .22 * vertical).tolist(),
               "grasp_open": grasp.tolist(), "grasp_closed": closed.tolist(),
               "lift": (closed + .65 * vertical).tolist()}
    for label, q in targets.items():
        if not np.isfinite(q).all():
            raise FullTaskError("Non-finite joint target")
        dynamic._require_within_limits(q, grid["joint_limits_deg"], label)
    return {"pen": pen, "raw_grid": raw, "calibration_kind": profile["kind"],
            "open_inverse": open_fit, "closed_inverse": closed_fit,
            "target_gripping_point_arm_m": target.tolist(),
            "targets": targets, "live_fingertip_matching": False,
            "coverage": {"inverse_bounds_deg": bounds.tolist(),
                         "table_normal_tolerance_m": profile["table_normal_tolerance_m"]}}


def run_right_transfer(config, args):
    """Transfer the verified single right-arm pick using the existing SDK path."""
    import time
    import threading
    import numpy as np
    import cv2
    from pymycobot import Mercury
    receipt = json.loads(args.pick_receipt.read_text())
    if receipt['boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
        raise FullTaskError('Pick receipt belongs to another robot boot')
    if not receipt.get('holding_verified'):
        raise FullTaskError('Carry requires a verified physical pick')
    folder = args.record_dir
    folder.mkdir(parents=True, exist_ok=False)
    out = {'phase': args.phase, 'state': 'starting', 'stages': [], 'pick_receipt': str(args.pick_receipt)}
    def save():
        (folder / 'result.json').write_text(json.dumps(out, indent=2))
    dynamic = _load_python_module(Path(__file__).with_name('dynamic_pen_pick.py'), 'right_transfer_grid')
    grid = dynamic.validate_grid(_yaml_module().safe_load(args.grid.read_text()), require_complete=True)
    if grid['arm'] != 'right' or not 1 <= args.joint_speed <= 100:
        raise FullTaskError('Transfer requires the right-arm grid and SDK speed 1..100')
    grid['motion']['speed'] = args.joint_speed
    targets = receipt['plan']['targets']
    if args.place_plan is not None:
        if args.phase == 'carry':
            raise FullTaskError('A placement plan cannot replace the pickup carry path')
        placement = json.loads(args.place_plan.read_text())
        if placement.get('boot_id') != receipt['boot_id'] or not placement.get('table_geometry_verified'):
            raise FullTaskError('Placement plan requires fresh verified table geometry')
        targets = placement['plan']['targets']
        out['place_plan'] = str(args.place_plan)
    if args.phase == 'carry':
        expected = receipt['final_feedback']['angles_deg']
        route = [('hover', targets['hover']), ('safe_transfer', targets['safe_transfer']),
                 ('park', config['safe_angles_deg']['right'])]
    else:
        expected = config['safe_angles_deg']['right']
        route = [('safe_transfer', targets['safe_transfer']), ('place_hover', targets['hover'])]
        if args.phase in ('place','release'):
            release = [a+(b-a)*(.020/.055) for a,b in zip(targets['grasp_closed'],targets['lift'])]
            route += [('place_release',release), ('release',release), ('retreat',targets['hover']), ('close_gripper',None),
                      ('safe_transfer_return',targets['safe_transfer']), ('park',expected)]
            if args.phase == 'release':
                expected = targets['hover']
                route = route[2:]
    arm = None
    try:
        arm = Mercury('/dev/right_arm')
        initial = dynamic._safe_feedback(arm)
        out['initial_feedback'] = initial
        if max(abs(a-b) for a,b in zip(initial['angles_deg'], expected)) > 1:
            raise FullTaskError('Right arm has moved since the expected transfer pose')
        limits = grid['joint_limits_deg']
        for label,target in route:
            out['state'] = label
            if label == 'release':
                arm.set_gripper_value(40,30)
                time.sleep(.6)
                out['stages'].append({'stage':label,'open_value':40})
                continue
            if label == 'close_gripper':
                arm.set_gripper_value(1,30)  # closes while the arm returns; no wait
                out['stages'].append({'stage':label,'close_value':1})
                continue
            tick = time.monotonic()
            feedback = dynamic._move_dynamic_waypoint(arm, {'resolved':True,'angles_deg':target}, grid,
                                                      label, runtime_limits=limits)
            out['stages'].append({'stage':label,'elapsed_s':time.monotonic()-tick,'feedback':feedback})
        out['state'] = ('parked_holding' if args.phase == 'carry' else
                        'placed_and_parked_visual_verification_required' if args.phase in ('place','release') else
                        'place_hover_reached')
        out['final_feedback'] = dynamic._safe_feedback(arm)
    except BaseException as exc:
        out.update(state='failed', error=repr(exc))
        raise
    finally:
        if arm is not None:
            dynamic._stop_best_effort(arm)
            arm.close()
        save()
    if args.skip_final_picture:
        # A warm fast-grasp service owns the cameras during the one-click mission.
        return out
    stereo =_load_python_module(Path(__file__).parents[2] / 'robotac_camera/scripts/stereo_calibrate.py',
                                'right_transfer_stereo')
    stream = stereo.PersistentArgusPair(width=640, height=480, startup_timeout=10)
    try:
        stream.start()
        until = time.monotonic()+1
        while time.monotonic()<until:
            left,right = stream.read_pair(timeout=4)
        cv2.imwrite(str(folder/'final_stereo.jpg'),np.hstack([left,right]))
    finally:
        stream.close()
    return out


def run_fast_single_grasp(config, args):
    """Warm perception once; execute each requested stationary cycle in one process."""
    import os
    import signal
    import threading
    import time
    import cv2
    import numpy as np
    from pymycobot import Mercury
    started = time.monotonic()
    root = args.record_dir
    root.mkdir(parents=True, exist_ok=False)
    vision = _load_python_module(Path(__file__).parents[2] /
        "robotac_camera/scripts/pen_yolo.py", "fast_single_vision")
    stereo = vision._load_sibling_module("stereo_calibrate.py", "fast_single_stereo")
    geometry = vision._load_sibling_module("pen_detect.py", "fast_single_geometry")
    dynamic = _load_python_module(Path(__file__).with_name("dynamic_pen_pick.py"), "fast_single_grid")
    dual = _load_python_module(Path(__file__).with_name("dual_pen_pick.py"), "fast_single_dual")
    grid = dynamic.validate_grid(_yaml_module().safe_load(args.grid.read_text()), require_complete=True)
    if grid["arm"] != "right" or any(not 1 <= v <= 100 for v in
        (args.joint_speed, args.transit_speed, args.gripper_speed)):
        raise FullTaskError("Fast stationary path requires the right-arm grid and a valid speed")
    grid["motion"]["speed"] = args.joint_speed
    profile = json.loads(args.grasp_profile.read_text())
    # Operator 2026-12-02 15:58: the jaws could go a little lower on the pen at A.
    profile["grasp_clearance_m"] = profile.get("grasp_clearance_m", 0.) - args.grasp_lower_mm / 1000.
    for key, path in (("grid_sha256", args.grid), ("handeye_sha256", args.handeye),
                      ("stereo_sha256", args.calibration)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != profile[key]:
            raise FullTaskError("Local grasp calibration does not match current " + key)
    matrix = np.asarray(_yaml_module().safe_load(args.handeye.read_text())["camera_to_arm_target"])
    dual_config = _yaml_module().safe_load((Path(__file__).parent.parent / "config/dual_pen_pick.yaml").read_text())
    calibration = stereo.load_calibration(args.calibration)
    # Pens lie on the table: reject stereo centres far from the calibrated table plane
    # (2026-12-02 02:36 empty grasp had a +24 mm centre; verified grasps were -2.5..+8.9 mm).
    table_window = (args.table_height_min_mm / 1000.0, args.table_height_max_mm / 1000.0)
    table_frame = None
    if profile.get("kind") == "screw_tcp_v1" and "table_reference_arm_m" in profile:
        table_frame = (np.asarray(profile["sdk_to_arm_rotation"], float) @ np.array([0., 1., 0.]),
                       np.asarray(profile["table_reference_arm_m"], float))

    def pen_arm_geometry(candidate):
        point = matrix[:3, :3] @ np.asarray(candidate["center_camera_m"], float) + matrix[:3, 3]
        if table_frame is None:
            return point, None
        return point, float((point - table_frame[1]) @ table_frame[0])

    def on_table(candidate):
        height = pen_arm_geometry(candidate)[1]
        return height is None or table_window[0] <= height <= table_window[1]

    def analyse_pair(left_frame, right_frame):
        return vision._analyse_frames(left_frame, right_frame, calibration, detector, .35, .55, 960,
                                      "0", .25, 1.2, .08, .22, cv2, geometry)

    def describe_pens(analysis):
        rows = []
        for candidate in analysis["pens"]:
            point, height = pen_arm_geometry(candidate)
            rows.append({"center_arm_m": point.tolist(), "height_above_table_m": height,
                         "confidence": candidate.get("confidence"), "length_m": candidate.get("length_m")})
        return rows

    detector = vision.YoloObbDetector(args.model)
    detector.detect(np.zeros((480, 640, 3), np.uint8), confidence=.35, iou=.55, imgsz=960, device="0")
    stream = stereo.PersistentArgusPair(width=640, height=480, startup_timeout=10)
    active = {"arm": None}
    def interrupt(*_):
        if active["arm"] is not None:
            dynamic._stop_best_effort(active["arm"])
        raise KeyboardInterrupt("Fast cycle interrupted")
    handlers = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        from scipy.optimize import least_squares  # noqa: F401  (pay the import during warm-up)
        stream.start()
        for _ in range(3):
            stream.read_pair(timeout=4)
        ready = {"state": "ready", "cold_startup_s": time.monotonic() - started,
                 "joint_speed": args.joint_speed, "transit_speed": args.transit_speed,
                 "gripper_speed": args.gripper_speed,
                 "pick_budget_s": 20, "live_fingertip_matching": False,
                 "scope": "stationary right-arm cycle within local calibration coverage"}
        (root / "ready.json").write_text(json.dumps(ready, indent=2))
        print(json.dumps(ready), flush=True)
        requests = sys.stdin if args.serve else [json.dumps({"op": "cycle"})]
        last_result = ready
        for line in requests:
            request = json.loads(line)
            if request.get("op") == "quit":
                break
            if request.get("op") not in ("plan", "cycle", "pick", "observe"):
                raise FullTaskError("Request op must be plan, cycle, pick, observe or quit")
            cycle_start = time.monotonic()
            folder = root / (datetime.now(timezone.utc).strftime("cycle_%Y%m%dT%H%M%S%fZ"))
            folder.mkdir()
            out = {"state": "observing", "started_utc": datetime.now(timezone.utc).isoformat(),
                   "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                   "joint_speed": args.joint_speed, "transit_speed": args.transit_speed,
                   "gripper_speed": args.gripper_speed,
                   "live_fingertip_matching": False, "holding_verified": False,
                   "base_motion_commands_sent": False, "stages": [], "record_dir": str(folder)}
            arm = None
            def save():
                (folder / "result.json").write_text(json.dumps(out, indent=2))
                (root / "latest.json").write_text(json.dumps(out, indent=2))
            def picture(label):
                l, r = stream.read_pair(timeout=4)
                cv2.imwrite(str(folder / (label + "_stereo.jpg")), np.hstack([l, r]))
            save()
            try:
                if request["op"] == "observe":
                    l, r = stream.read_pair(timeout=4)
                    cv2.imwrite(str(folder / "observe_stereo.jpg"), np.hstack([l, r]))
                    views = [describe_pens(analyse_pair(l, r))]
                    for _ in range(2):
                        l, r = stream.read_pair(timeout=4)
                        views.append(describe_pens(analyse_pair(l, r)))
                    out.update(state="observed_no_actuation", views=views,
                               table_height_window_m=list(table_window))
                    save()
                    print(json.dumps(out), flush=True)
                    last_result = out
                    continue
                tracker = geometry.StablePenTracker(required_frames=3, max_center_shift_m=.015)
                inference = []
                table_rejections = []
                for index in range(8):
                    l, r = stream.read_pair(timeout=4)
                    tick = time.monotonic()
                    analysis = analyse_pair(l, r)
                    inference.append(time.monotonic() - tick)
                    eligible = [p for p in analysis["pens"] if on_table(p)]
                    rejected = [pen_arm_geometry(p)[1] for p in analysis["pens"] if not on_table(p)]
                    if rejected:
                        table_rejections.append(rejected)
                    stable = tracker.update([max(eligible, key=lambda p: p["confidence"])] if eligible else [])
                    if stable:
                        break
                out["table_height_rejections_m"] = table_rejections
                if not stable:
                    out.update(vision_s=time.monotonic()-cycle_start,
                               inference_frame_s=inference, last_analysis=analysis,
                               last_geometry_rejections=getattr(detector,"last_rejections",[]))
                    cv2.imwrite(str(folder/"recognition_failed_stereo.jpg"),np.hstack([l,r]))
                    raise FullTaskError("No stable complete pen on the table plane")
                pen = stable[0]
                pen_point, pen_height = pen_arm_geometry(pen)
                out.update(vision_s=time.monotonic() - cycle_start, inference_frame_s=inference,
                           observed_pen=pen, pen_height_above_table_m=pen_height)
                picture("observed")
                tick = time.monotonic()
                plan = plan_fast_local_grasp(pen, profile, grid, matrix, dual_config, dynamic, dual)
                out.update(plan=plan, planning_s=time.monotonic() - tick)
                (folder / "plan.json").write_text(json.dumps(plan, indent=2))
                if request["op"] == "plan":
                    out["state"] = "plan_ready_no_actuation"
                    save()
                    print(json.dumps(out), flush=True)
                    continue
                arm = Mercury("/dev/right_arm")
                active["arm"] = arm
                # The SDK sometimes returns an empty UART reply; retry reads a few times.
                for method_name in ("is_power_on", "is_moving", "get_error_information", "get_angles", "get_coords"):
                    original_method = getattr(arm, method_name)
                    def read_reply(*values, _method=original_method, **kwargs):
                        for attempt in range(3):
                            value = _method(*values, **kwargs)
                            if value is not None:
                                return value
                            time.sleep(.02)
                        return None
                    setattr(arm, method_name, read_reply)
                initial = dynamic._safe_feedback(arm)
                limits = grid["joint_limits_deg"]
                expected = config["safe_angles_deg"]["right"]
                if max(abs(a - b) for a, b in zip(initial["angles_deg"], expected)) > 2:
                    raise FullTaskError("Fast cycle must start from configured parked right arm")
                head = [arm.get_angle(11), arm.get_angle(12)]
                if any(v is None for v in head) or abs(head[0] + 32) > .5 or abs(head[1]) > .5:
                    raise FullTaskError("Head outside calibrated center view")
                out.update(initial_feedback=initial, head_deg=head)
                def move(label, target):
                    grid["motion"]["speed"] = (args.transit_speed if label in
                        ("safe_transfer", "hover", "safe_transfer_return", "park") else args.joint_speed)
                    tick = time.monotonic()
                    out["state"] = label
                    feedback = dynamic._move_dynamic_waypoint(arm, {"resolved": True, "angles_deg": target},
                                                              grid, label, runtime_limits=limits)
                    out["stages"].append({"stage": label, "elapsed_s": time.monotonic() - tick,
                                          "joint_speed": grid["motion"]["speed"], "feedback": feedback})
                def grip(value, wait):
                    arm.set_gripper_value(value, args.gripper_speed)
                    time.sleep(wait)
                targets = plan["targets"]
                arm.set_gripper_mode(0)
                arm.set_gripper_enabled(1)
                grip(40, 0)  # opens while the arm moves
                move("safe_transfer", targets["safe_transfer"])
                move("hover", targets["hover"])
                move("approach", targets["approach"])
                move("grasp_open", targets["grasp_open"])
                # Close fully in place and wait before lifting. The former half-close plus upward
                # closure_compensation move let the pen slip out (operator observation 2026-12-02 15:08).
                grip(1, args.close_wait_s)
                move("lift", targets["lift"])
                out.update(request_to_lift_pose_s=time.monotonic() - cycle_start,
                           lift_motion_within_budget=time.monotonic() - cycle_start <= 20,
                           physical_pick_budget_met=None)
                picture("lifted")
                if request["op"] == "pick":
                    # Holding is confirmed by the mission after carry (table view with the arm out of sight).
                    out["holding_verified"] = True
                    out["state"] = "lifted_holding_verified"
                else:
                    move("place_closed", targets["grasp_closed"])
                    move("release_compensation", targets["grasp_open"])
                    grip(40, .6)
                    move("retreat", targets["hover"])
                    picture("placed_and_retreated")
                    move("safe_transfer_return", targets["safe_transfer"])
                    move("park", expected)
                    picture("parked")
                    out["state"] = "motion_cycle_completed_visual_verification_required"
            except BaseException as exc:
                out.update(state="failed", error=repr(exc))
                if arm is not None:
                    dynamic._stop_best_effort(arm)
            finally:
                if arm is not None:
                    out["final_feedback"] = dynamic._safe_feedback(arm)
                    dynamic._stop_best_effort(arm)
                    arm.close()
                    active["arm"] = None
                out.update(cycle_elapsed_s=time.monotonic() - cycle_start,
                           finished_utc=datetime.now(timezone.utc).isoformat())
                save()
            last_result = out
            print(json.dumps({k: v for k, v in out.items() if k != "plan"}), flush=True)
            if out["state"] == "failed" and arm is not None:
                break
        return last_result
    finally:
        stream.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def run_single_mission(config, args):
    """One-click right-arm mission S -> A pick -> B place -> S.

    Reuses the staged interfaces that completed the 2026-12-02 mission: station_goal.py for
    each Nav2 goal, a warm fast-grasp service for pick/observe and right-transfer for carry/place.
    Every stage must report success before the next one starts; failures stop the mission.
    """
    import queue
    import signal
    import threading
    import time
    import numpy as np
    started = time.monotonic()
    root = args.record_dir
    root.mkdir(parents=True, exist_ok=False)
    tag = root.name
    script = str(Path(__file__).resolve())
    common = ["--config", str(args.config)]
    out = {"state": "starting", "started_utc": datetime.now(timezone.utc).isoformat(),
           "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
           "station_root": str(args.station_root), "stages": [], "record_dir": str(root)}
    children = []

    def save():
        (root / "mission.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    def stage(name, **values):
        row = dict(stage=name, elapsed_s=time.monotonic() - started, **values)
        out["stages"].append(row)
        out["state"] = name
        save()
        print(json.dumps({"mission_stage": name, "elapsed_s": round(row["elapsed_s"], 3)},
                         ensure_ascii=False), flush=True)

    def terminate(*_):
        raise KeyboardInterrupt("single mission terminated")

    previous = {s: signal.signal(s, terminate) for s in (signal.SIGTERM,)}

    def run_child(label, argv):
        tick = time.monotonic()
        with (root / (label + ".log")).open("w") as log:
            child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
            children.append(child)
            code = child.wait()
            children.remove(child)
        return code, time.monotonic() - tick

    def prepare_nav(station, label, backoff, attempt=1):
        """Start station_goal.py now (imports, TF, Nav2 discovery) and let it wait for "go"."""
        run = "%s_%s_%d" % (tag, label, attempt)
        argv = [sys.executable, "-u", str(args.station_script), "--root", str(args.station_root),
                "--station", station, "--run", run, "--wait-go",
                "--backoff-m", str(args.backoff_m if backoff else 0.0),
                "--backoff-speed", str(args.backoff_speed)]
        log = (root / (run + ".log")).open("w")
        child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                 universal_newlines=True)
        children.append(child)
        return dict(station=station, label=label, backoff=backoff, attempt=attempt, run=run,
                    child=child, log=log)

    def cancel_nav(nav):
        if nav is not None and nav["child"].poll() is None:
            nav["child"].stdin.close()  # EOF before "go": exits without moving
            nav["child"].wait(timeout=10)
            children.remove(nav["child"])
            nav["log"].close()

    def navigate(nav):
        while True:
            tick = time.monotonic()
            child = nav["child"]
            child.stdin.write("go\n")
            child.stdin.flush()
            code = child.wait()
            children.remove(child)
            nav["log"].close()
            path = args.station_root / "goals" / nav["run"] / "result.json"
            result = json.loads(path.read_text()) if path.exists() else {"error": "missing result"}
            stage("navigate_" + nav["label"], attempt=nav["attempt"], exit_code=code,
                  wall_s=time.monotonic() - tick, backoff=result.get("backoff"),
                  goal_s=result.get("elapsed_s"),
                  passed=bool(result.get("passed")), status=result.get("status"),
                  map_position_error_m=result.get("map_position_error_m"),
                  yaw_error_rad=result.get("yaw_error_rad"), error=result.get("error"),
                  result_file=str(path))
            if result.get("passed"):
                return result
            if nav["attempt"] >= args.nav_attempts:
                raise FullTaskError("Navigation to %s failed after %d attempts"
                                    % (nav["station"], args.nav_attempts))
            # Retry without reversing again only if the reverse already happened.
            nav = prepare_nav(nav["station"], nav["label"], nav["backoff"] and not result.get("backoff"),
                              nav["attempt"] + 1)

    # Resident grasp service: started once per boot and kept warm between missions, so the
    # ~25 s torch/CUDA/camera start-up is not paid at A. Requests go through a FIFO, replies are
    # JSON lines in its log. Ctrl-C of a mission sends SIGINT to it (stops the arm; next run restarts it).
    import os
    service_dir = args.service_dir or (args.record_dir.parent / ("grasp_resident_" + out["boot_id"][:8]))
    service_dir.mkdir(parents=True, exist_ok=True)
    fifo, service_log_path, pid_path = (service_dir / "requests.fifo", service_dir / "service.log",
                                        service_dir / "service.pid")

    def service_pid():
        try:
            pid = int(pid_path.read_text())
            if b"fast-grasp" in Path("/proc/%d/cmdline" % pid).read_bytes():
                return pid
        except (OSError, ValueError):
            pass
        return None

    replies = queue.Queue()
    log_reader = {"stop": False}
    service_args = ["fast-grasp", "--execute", "--serve",
                    "--joint-speed", str(args.joint_speed), "--transit-speed", str(args.transit_speed),
                    "--gripper-speed", str(args.gripper_speed), "--grasp-lower-mm", str(args.grasp_lower_mm),
                    "--model", str(args.model),
                    "--calibration", str(args.calibration), "--grid", str(args.grid),
                    "--handeye", str(args.handeye), "--grasp-profile", str(args.grasp_profile)]
    args_path = service_dir / "service_args.json"
    running = service_pid()
    if running is not None and (not args_path.exists() or json.loads(args_path.read_text()) != service_args):
        os.kill(running, signal.SIGINT)  # parameters changed: restart the resident service
        until = time.monotonic() + 15
        while service_pid() is not None and time.monotonic() < until:
            time.sleep(.2)
        if service_pid() is not None:
            raise FullTaskError("Old grasp service %d did not exit" % running)
    service_log_path.touch()
    log_offset = service_log_path.stat().st_size
    fresh_service = service_pid() is None
    if fresh_service:
        if not fifo.exists():
            os.mkfifo(str(fifo))
        fd = os.open(str(fifo), os.O_RDWR)  # read-write: the service never sees EOF between missions
        with service_log_path.open("a") as log:
            started_service = subprocess.Popen(
                [sys.executable, "-u", script] + common + service_args +
                ["--record-dir", str(service_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S"))],
                stdin=fd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        os.close(fd)
        pid_path.write_text(str(started_service.pid))
        args_path.write_text(json.dumps(service_args))
    out["grasp_service"] = {"dir": str(service_dir), "pid": service_pid(), "fresh": fresh_service}

    def read_service():
        with service_log_path.open() as log:
            log.seek(log_offset)
            pending = ""
            while not log_reader["stop"]:
                chunk = log.readline()
                if not chunk:
                    if service_pid() is None:
                        replies.put(None)
                        return
                    time.sleep(.05)
                    continue
                pending += chunk
                if not pending.endswith("\n"):
                    continue
                line, pending = pending, ""
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict) and "state" in value:
                    replies.put(value)

    threading.Thread(target=read_service, daemon=True).start()

    def request(op, timeout):
        fd = os.open(str(fifo), os.O_WRONLY | os.O_NONBLOCK)
        try:
            os.write(fd, (json.dumps({"op": op}) + "\n").encode())
        finally:
            os.close(fd)
        return reply(timeout)

    def reply(timeout, want_ready=False):
        until = time.monotonic() + timeout
        while True:
            try:
                value = replies.get(timeout=max(.1, until - time.monotonic()))
            except queue.Empty:
                raise FullTaskError("Grasp service did not answer within %.0f s" % timeout)
            if value is None:
                raise FullTaskError("Grasp service exited unexpectedly; see %s" % service_log_path)
            if value.get("state") == "ready" and not want_ready:
                continue  # a service still warming up when this mission connected
            return value

    next_nav = None
    try:
        save()
        if args.warm_only:
            if fresh_service:
                ready = reply(180, want_ready=True)
                stage("grasp_service_ready", cold_startup_s=ready.get("cold_startup_s"))
            out["state"] = "completed"
            return out
        # Model and cameras warm up while the base drives to A (only when the service is fresh).
        if args.resume_pick_receipt is None:
            navigate(prepare_nav("A", "to_A", args.start_backoff))
        if fresh_service:
            ready = reply(180, want_ready=True)
            if ready.get("state") != "ready":
                raise FullTaskError("Grasp service not ready: %s" % ready.get("state"))
            stage("grasp_service_ready", cold_startup_s=ready.get("cold_startup_s"))

        def transfer(phase, speed, receipt_path, suffix=""):
            folder = root / ("transfer_" + phase + suffix)
            argv = [sys.executable, "-u", script] + common + [
                "right-transfer", "--execute", "--phase", phase, "--pick-receipt", str(receipt_path),
                "--grid", str(args.grid),
                "--record-dir", str(folder), "--skip-final-picture"]
            if speed is not None:
                argv += ["--joint-speed", str(speed)]
            code, seconds = run_child("transfer_" + phase + suffix, argv)
            path = folder / "result.json"
            result = json.loads(path.read_text()) if path.exists() else {"state": "missing"}
            stage("transfer_" + phase, exit_code=code, wall_s=seconds, transfer_state=result.get("state"),
                  error=result.get("error"))
            if code != 0 or result.get("state") == "failed":
                raise FullTaskError("right-transfer %s failed: %s" % (phase, result.get("error")))
            return result

        def pen_frames_near(point, normal, low, high, radius):
            observed = request("observe", 60)
            frames = 0
            for view in observed.get("views", []):
                for pen in view:
                    offset = np.asarray(pen["center_arm_m"]) - point
                    height = float(offset @ normal)
                    if low <= height <= high and float(np.linalg.norm(offset - normal * height)) <= radius:
                        frames += 1
                        break
            return frames, observed.get("record_dir")

        receipt = None
        receipt_path = root / "pick_receipt.json"
        if args.resume_pick_receipt is not None:
            # Continue at A with a pen already held and verified (arm parked, gripper closed).
            receipt = json.loads(args.resume_pick_receipt.read_text())
            if receipt.get("boot_id") != out["boot_id"] or not receipt.get("holding_verified"):
                raise FullTaskError("Resume receipt must be a verified pick from this boot")
            receipt_path.write_text(json.dumps(receipt, indent=2))
            stage("resume_holding_pen", receipt=str(args.resume_pick_receipt))
        for attempt in range(1, (0 if receipt else args.pick_attempts) + 1):
            answer = request("pick", 150)
            cycle = Path(answer["record_dir"]) / "result.json"
            result = json.loads(cycle.read_text())
            stage("pick", attempt=attempt, pick_state=result.get("state"), error=result.get("error"),
                  request_to_lift_pose_s=result.get("request_to_lift_pose_s"),
                  pen_height_above_table_m=result.get("pen_height_above_table_m"),
                  cycle_dir=str(cycle.parent))
            if result.get("state") == "empty_grasp_parked":
                continue
            if result.get("state") == "failed" and "initial_feedback" not in result:
                continue  # recognition/planning failed before the arm was opened
            if result.get("state") != "lifted_holding_verified":
                raise FullTaskError("Pick failed after arm actuation: %s" % result.get("error"))
            receipt_path.write_text(json.dumps(result, indent=2))
            if next_nav is None:  # initialise the A->B goal while the arm parks
                next_nav = prepare_nav("B", "to_B", True)
            transfer("carry", None, receipt_path, "_%d" % attempt)
            # With the gripper out of view, the pen must no longer lie at the grasp point on A.
            normal = np.asarray(result["plan"]["table_normal_arm"], float)
            grip_point = np.asarray(result["plan"]["target_gripping_point_arm_m"], float)
            frames, folder = pen_frames_near(grip_point, normal, -.035, .025, .05)
            stage("pick_check_after_carry", attempt=attempt, frames_pen_still_on_A=frames,
                  observe_dir=folder, holding=frames < 2)
            if frames < 2:
                receipt = result
                break
            # Empty: the arm is parked with a closed gripper; the next pick opens it first.
        if receipt is None:
            raise FullTaskError("No verified pick after %d attempts" % args.pick_attempts)

        if next_nav is None:  # resumed while holding the pen
            next_nav = prepare_nav("B", "to_B", True)
        nav, next_nav = next_nav, None
        navigate(nav)
        next_nav = prepare_nav("S", "return_S", True)  # initialise while placing
        transfer("place", args.place_joint_speed, receipt_path)

        # Placement check with the warm cameras: the pen must lie near the release point,
        # between the A-table plane and 70 mm below it (B is lower than A).
        frames, folder = pen_frames_near(np.asarray(receipt["plan"]["target_gripping_point_arm_m"], float),
                                         np.asarray(receipt["plan"]["table_normal_arm"], float),
                                         -.07, .02, .10)
        placed = frames >= 2
        stage("placement_check", placed_verified=placed, frames_with_pen=frames, observe_dir=folder)
        if not placed:
            raise FullTaskError("Pen not seen on B after release; arm is parked, check B table")
        nav, next_nav = next_nav, None
        navigate(nav)
        out["state"] = "completed"
    except BaseException as exc:
        out["state"] = "failed"
        out["error"] = repr(exc)
        if isinstance(exc, KeyboardInterrupt) and service_pid() is not None:
            os.kill(service_pid(), signal.SIGINT)  # stop the arm if a pick is running
        if not isinstance(exc, (FullTaskError, KeyboardInterrupt)):
            raise
    finally:
        log_reader["stop"] = True
        try:
            cancel_nav(next_nav)
        except Exception:
            pass
        deadline = time.monotonic() + 15
        for child in list(children):
            while child.poll() is None and time.monotonic() < deadline:
                time.sleep(.1)
            if child.poll() is None:
                child.send_signal(signal.SIGINT)  # children stop the arm / cancel Nav2 goals on SIGINT
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.terminate()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        out["total_s"] = time.monotonic() - started
        out["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        print(json.dumps({k: out[k] for k in ("state", "total_s", "record_dir") if k in out}
                         if "error" not in out else
                         {"state": out["state"], "error": out["error"], "record_dir": str(root)},
                         ensure_ascii=False), flush=True)
    return out


def build_parser():
    parser = argparse.ArgumentParser(description="ROBOTAC导航夹取放置全自动任务")
    parser.add_argument("--config", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("single-grasp", help="Measured single-arm grid grasp with stereo and motor records")
    single.add_argument("--execute", action="store_true")
    single.add_argument("--arm", choices=["left","right"], default="right")
    single.add_argument("--phase", choices=["hover", "align", "servo", "grasp", "place"], default="hover")
    single.add_argument("--depth-fraction", type=float, default=.62)
    single.add_argument("--joint-speed", type=int, default=12, help="Joint speed 1..100; default 12")
    single.add_argument("--model", type=Path, required=True)
    single.add_argument("--calibration", type=Path, required=True)
    single.add_argument("--grid", type=Path, required=True)
    single.add_argument("--handeye", type=Path, required=True)
    single.add_argument("--record-dir", type=Path, required=True)
    fast = commands.add_parser("fast-grasp", help="Warm right-arm local grasp cycle without live fingertip matching")
    fast.add_argument("--execute", action="store_true")
    fast.add_argument("--serve", action="store_true", help="Prewarm once, then read plan/cycle/quit JSON requests")
    fast.add_argument("--via-ros-base", action="store_true", help="Read the active chassis bridge's ROS feedback")
    fast.add_argument("--joint-speed", type=int, default=12)
    fast.add_argument("--transit-speed", type=int, default=20)
    fast.add_argument("--gripper-speed", type=int, default=30)
    fast.add_argument("--table-height-min-mm", type=float, default=-25.0)
    fast.add_argument("--table-height-max-mm", type=float, default=16.0)
    fast.add_argument("--close-wait-s", type=float, default=1.2)
    fast.add_argument("--grasp-lower-mm", type=float, default=3.0,
                      help="Lower the gripping point along the table normal (mm)")
    for name in ("model", "calibration", "grid", "handeye", "grasp-profile", "record-dir"):
        fast.add_argument("--" + name, type=Path, required=True)
    transfer = commands.add_parser('right-transfer', help='Carry one verified pen with the right arm')
    transfer.add_argument('--execute', action='store_true')
    transfer.add_argument('--phase', choices=('carry', 'place-hover', 'place', 'release'), required=True)
    transfer.add_argument('--joint-speed', type=int, default=20)
    transfer.add_argument('--place-plan', type=Path)
    transfer.add_argument('--skip-final-picture', action='store_true')
    transfer.add_argument('--base-monitor', type=Path, help='unused; accepted for old command lines')
    for name in ('pick-receipt', 'grid', 'record-dir'):
        transfer.add_argument('--'+name, type=Path, required=True)
    mission = commands.add_parser("single-mission",
                                  help="One-click right-arm S->A pick->B place->S using the existing stages")
    mission.add_argument("--execute", action="store_true")
    mission.add_argument("--pick-attempts", type=int, default=3)
    mission.add_argument("--backoff-m", type=float, default=0.30)
    mission.add_argument("--start-backoff", action="store_true",
                         help="Reverse first when the mission starts in front of a table (e.g. at B)")
    mission.add_argument("--backoff-speed", type=float, default=0.15)
    mission.add_argument("--resume-pick-receipt", type=Path,
                         help="Robot parked at A holding a verified pen: continue from leaving A")
    mission.add_argument("--nav-attempts", type=int, default=2)
    mission.add_argument("--joint-speed", type=int, default=12)
    mission.add_argument("--transit-speed", type=int, default=20)
    mission.add_argument("--gripper-speed", type=int, default=30)
    mission.add_argument("--grasp-lower-mm", type=float, default=3.0,
                         help="Lower the gripping point along the table normal (mm); the resident service restarts when it changes")
    mission.add_argument("--place-joint-speed", type=int, default=12)
    mission.add_argument("--base-monitor", type=Path, help="unused; accepted for old command lines")
    mission.add_argument("--service-dir", type=Path,
                         help="Resident grasp service directory (default oneclick/grasp_resident_<boot>)")
    mission.add_argument("--warm-only", action="store_true",
                         help="Only start the resident grasp service and wait until it is warm")
    for name in ("station-root", "station-script", "model", "calibration", "grid",
                 "handeye", "grasp-profile", "record-dir"):
        mission.add_argument("--" + name, type=Path, required=True)
    commands.add_parser("plan", help="只离线验证全部任务配置")
    run = commands.add_parser("run", help="执行完整自动任务")
    run.add_argument("--execute", action="store_true")
    start_check = commands.add_parser(
        "start-check", help="只移动并验证双臂任务起始姿态"
    )
    start_check.add_argument("--execute", action="store_true")
    adaptive = commands.add_parser("adaptive-plan", help="Calculate a visual-servo step without hardware I/O")
    adaptive.add_argument("--scan", type=Path, required=True)
    adaptive.add_argument("--feedback", type=Path)
    adaptive.add_argument("--calibration", type=Path)
    approach = commands.add_parser("local-approach", help="Re-observe and make short base corrections toward the table")
    approach.add_argument("--execute", action="store_true")
    approach.add_argument("--model", type=Path)
    approach.add_argument("--calibration", type=Path)
    approach.add_argument("--motion-script", type=Path, required=True)
    approach.add_argument("--footprint-config", type=Path, required=True)
    approach.add_argument("--record-dir", type=Path, required=True)
    return parser


def _load_python_module(path, module_name):
    source = Path(path).resolve()
    specification = importlib.util.spec_from_file_location(module_name, str(source))
    if specification is None or specification.loader is None:
        raise FullTaskError("无法加载运行模块：{}".format(source))
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _runtime_modules(config):
    dual_script = Path(__file__).with_name("dual_pen_pick.py")
    relocation_script = Path(__file__).with_name("pen_relocation.py")
    goal_script = (
        Path(config["navigation"]["points_config"]).parent.parent
        / "scripts"
        / "goal.py"
    )
    return {
        "dual": _load_python_module(dual_script, "robotac_full_task_dual_runtime"),
        "relocation": _load_python_module(
            relocation_script, "robotac_full_task_relocation_runtime"
        ),
        "goal": _load_python_module(goal_script, "robotac_full_task_goal_runtime"),
        "camera": _load_python_module(
            config["scanner"]["script"], "robotac_full_task_camera_runtime"
        ),
    }


def validate_linked_configurations(config):
    """离线加载双臂和搬运配置；不导入ROS、相机后端或pymycobot。"""

    dual = _load_python_module(
        Path(__file__).with_name("dual_pen_pick.py"),
        "robotac_full_task_dual_offline",
    )
    relocation = _load_python_module(
        Path(__file__).with_name("pen_relocation.py"),
        "robotac_full_task_relocation_offline",
    )
    dual_config = dual.load_config(config["dual_config"])
    relocation_config = relocation.load_config(config["relocation_config"])
    return {
        "full_task_sha256": canonical_sha256(config),
        "dual_config_sha256": canonical_sha256(dual_config),
        "relocation_config_sha256": canonical_sha256(relocation_config),
        "full_task_status": config["status"],
        "relocation_status": relocation_config["status"],
    }


def require_relocation_ready_for_mission(config, relocation_config):
    """Require evidence only for relocation directions enabled by the mission."""

    if not isinstance(relocation_config, dict):
        raise FullTaskError("搬运配置必须为字典")
    if relocation_config.get("status") != "complete":
        raise FullTaskError("搬运配置尚未complete，禁止完整自动任务")
    directions = relocation_config.get("directions")
    if not isinstance(directions, dict):
        raise FullTaskError("搬运配置缺少directions")
    enabled = config["relocation"]
    for direction in ("left_to_right", "right_to_left"):
        if enabled[direction] and (
            not isinstance(directions.get(direction), dict)
            or directions[direction].get("status") != "complete"
        ):
            raise FullTaskError("搬运方向{}尚未complete".format(direction))
    return relocation_config


def main(argv=None, config_loader=load_config, runtime_factory=None):
    args = build_parser().parse_args(argv)
    if args.command in ("run", "start-check", "local-approach", "single-grasp", "fast-grasp", "right-transfer",
                        "single-mission") and not args.execute:
        print("[FAIL] {}必须显式添加--execute；未构造任何真机对象".format(args.command))
        return 2
    try:
        config = config_loader(args.config)
        if args.command == "single-mission":
            result = run_single_mission(config, args)
            return 0 if result.get("state") == "completed" else 2
        if args.command == 'right-transfer':
            print(json.dumps(run_right_transfer(config,args)))
            return 0
        if args.command == "fast-grasp":
            result = run_fast_single_grasp(config, args)
            return 2 if result.get("state") == "failed" else 0
        if args.command == "single-grasp":
            result = run_single_grid_grasp(config, args)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 2 if result["state"] == "failed" else 0
        if args.command == "local-approach":
            result = run_local_visual_approach(config, args)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["state"] == "target_in_working_region" else 2
        if args.command == "adaptive-plan":
            scan = json.loads(args.scan.read_text(encoding="utf-8"))
            feedback = json.loads(args.feedback.read_text(encoding="utf-8")) if args.feedback else None
            calibration = json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else None
            result = plan_adaptive_single_grasp(scan, feedback, calibration)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["state"] == "joint_step_computed" else 2
        if args.command == "plan":
            linked = (
                validate_linked_configurations(config)
                if config_loader is load_config
                else {"full_task_sha256": canonical_sha256(config)}
            )
            print(json.dumps({
                "command": "plan",
                "result": "passed",
                "status": config["status"],
                "config_sha256": canonical_sha256(config),
                "linked_configs": linked,
            }, ensure_ascii=False, indent=2))
            return 0
        require_ready(config)
        if args.command == "start-check":
            factory = runtime_factory or build_start_check_runtime
            result = run_start_check(config, factory(config))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        factory = runtime_factory or build_production_runtime
        runtime = factory(config)
        journal = MissionJournal(config["records_directory"])
        context = run_automatic_mission(config, runtime, journal)
        print(json.dumps({
            "command": "run",
            "result": mission_outcome(context),
            "summary_file": str(journal.summary_path),
        }, ensure_ascii=False, indent=2))
        return 0
    except FullTaskError as exc:
        print("[FAIL] {}".format(exc))
        return 1
    except KeyboardInterrupt:
        print("[WARN] 全任务被中断")
        return 130
    except Exception as exc:
        print("[FAIL] 全任务异常：{}".format(exc))
        return 1


def build_production_runtime(config):
    """在显式--execute门之后延迟构造ROS、相机和双臂适配器。"""

    modules = _runtime_modules(config)
    dual = modules["dual"]
    relocation = modules["relocation"]
    goal = modules["goal"]
    camera = modules["camera"]
    dual_config = dual.load_config(config["dual_config"])
    relocation_config = relocation.load_config(config["relocation_config"])

    try:
        from pymycobot import Mercury
    except ImportError as exc:
        raise FullTaskError("缺少pymycobot，无法构造机械臂") from exc

    arms = {}
    try:
        for side in ("left", "right"):
            device = dual_config["arms"][side]["device"]
            dual.ensure_device_ready(device)
            arm = Mercury(device)
            arms[side] = arm
            if arm.is_power_on() not in (1, True):
                raise FullTaskError("{}臂未上电".format(side))
            dual._require_arm_safe(arm, side)
    except Exception:
        if arms:
            dual.stop_all_best_effort(arms)
        for arm in arms.values():
            dual._close_arm(arm)
        raise

    planner_fn = dual._production_planner()

    def planner(scan):
        return dual.build_coordinated_plan(scan, dual_config, planner_fn)

    def scanner(**kwargs):
        right_device = dual_config["arms"]["right"]["device"]

        def existing_right_arm(device):
            if str(device) != str(right_device):
                raise FullTaskError("扫描器请求了非右臂设备：{}".format(device))
            return arms["right"]

        arguments = argparse.Namespace(
            model=Path(kwargs["model"]),
            calibration=Path(kwargs["calibration"]),
            config=Path(kwargs["config"]),
            record_dir=Path(kwargs["record_dir"]),
            confidence=kwargs["confidence"],
            iou=kwargs["iou"],
            imgsz=kwargs["imgsz"],
            device=kwargs["device"],
            stable_frames=kwargs["stable_frames"],
            view_timeout=kwargs["view_timeout_s"],
            fps=8.0,
            min_depth_m=0.25,
            max_depth_m=1.20,
            min_pen_length_m=0.08,
            max_pen_length_m=0.22,
            execute=bool(kwargs["execute"]),
        )
        return camera.run_scan_result(
            arguments,
            arm_factory=existing_right_arm,
        )

    def relocation_adapter(dual_plan, confirmation_mode):
        # Relocation is selected only after the fresh pickup scan and plan.
        # Defer this gate until this adapter is actually invoked so ordinary
        # parallel/sequential pickup does not depend on an unused route.
        require_relocation_ready_for_mission(config, relocation_config)
        plan = relocation.build_relocation_plan(
            dual_plan,
            relocation_config,
            planner_fn,
            dual_config=dual_config,
        )
        source_arm = plan["source_arm"]
        arm = arms[source_arm]
        pickup = relocation.execute_pickup(
            plan, arm, relocation_config, confirmation_mode=confirmation_mode
        )
        transfer = relocation.execute_transfer(plan, arm, relocation_config)
        release = relocation.execute_release(
            plan, arm, relocation_config, confirmation_mode=confirmation_mode
        )
        released_at = datetime.now(timezone.utc).isoformat()
        return {
            "source_arm": source_arm,
            "confirmation_mode": confirmation_mode,
            "records": [pickup, transfer, release],
            "rescan_required": True,
            "relocation_plan_id": plan["relocation_plan_id"],
            "release_time": released_at,
        }

    def open_grippers(active_arms, value, speed):
        policy = dual_config["gripper"]
        if int(policy["open_value"]) != value or policy["speed"] != speed:
            raise FullTaskError("固定放置开爪参数与第一阶段配置不一致")
        dual._open_grippers_parallel(active_arms, dual_config)

    return {
        "arms": arms,
        "dual_config": dual_config,
        "start_motion": dual.execute_motion_stage,
        "navigator": goal.navigate_named_point,
        "cancel_navigation": goal.command_cancel,
        "scanner": scanner,
        "planner": planner,
        "plan_validator": dual.validate_executable_plan,
        "relocation": relocation_adapter,
        "dual_grasp": dual.execute_grasp,
        "motion": dual.execute_motion_stage,
        "open_grippers": open_grippers,
        "stop_arms": dual.stop_all_best_effort,
    }


def build_start_check_runtime(config):
    """只加载双臂模块并连接六轴机械臂，不加载导航、相机或搬运模块。"""

    dual = _load_python_module(
        Path(__file__).with_name("dual_pen_pick.py"),
        "robotac_full_task_start_check_dual",
    )
    dual_config = dual.load_config(config["dual_config"])
    try:
        from pymycobot import Mercury
    except ImportError as exc:
        raise FullTaskError("缺少pymycobot，无法构造机械臂") from exc

    arms = {}
    try:
        for side in ("left", "right"):
            device = dual_config["arms"][side]["device"]
            dual.ensure_device_ready(device)
            arm = Mercury(device)
            arms[side] = arm
            if arm.is_power_on() not in (1, True):
                raise FullTaskError("{}臂未上电".format(side))
            dual._require_arm_safe(arm, side)
    except Exception:
        if arms:
            dual.stop_all_best_effort(arms)
        for arm in arms.values():
            dual._close_arm(arm)
        raise

    return {
        "arms": arms,
        "dual_config": dual_config,
        "start_motion": dual.execute_motion_stage,
        "stop_arms": dual.stop_all_best_effort,
    }


if __name__ == "__main__":
    sys.exit(main())
