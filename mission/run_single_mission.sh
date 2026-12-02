#!/bin/bash
# 一键运行右臂单臂任务：S -> A 抓笔 -> B 放笔 -> 返回 S。
# 前提：底盘桥接/雷达/AMCL/Nav2 已运行并完成定位；机器人停在 S；右臂收拢；笔在 A 桌。
# 常用参数：--warm-only（只预热常驻抓取服务）、--start-backoff（从桌前出发）、
#           --grasp-lower-mm N（抓取点下压，默认 3）、--resume-pick-receipt <pick_receipt.json>。
# Ctrl-C 会停臂、取消导航目标并发零速。
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source /opt/ros/galactic/setup.bash
source /home/elephant/mercury_x1_ros2/install/setup.bash
export ROS_DOMAIN_ID=227 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=${CYCLONEDDS_URI:-file://$ROOT/navigation/cyclonedds.xml}

for node in amcl bt_navigator controller_server; do
  pgrep -f "/lib/nav2_[a-z_]*/$node " >/dev/null || { echo "[FAIL] $node 未运行，先恢复定位导航"; exit 1; }
done
pgrep -f effective_base_bridge >/dev/null || { echo "[FAIL] 底盘桥接未运行"; exit 1; }
# 常驻抓取服务（fast-grasp）可以在运行；停止它：pkill -INT -f "robotac_full_task.py.*fast-grasp"
if pgrep -f "robotac_full_task.py.*(right-transfer|single-mission)" >/dev/null; then
  echo "[FAIL] 已有机械臂任务进程在运行"; exit 1
fi

# 别的目录启动的常驻抓取服务会占住相机：先停掉（空闲时停止，不影响机械臂）
for pid in $(pgrep -f "robotac_full_task.py.*fast-grasp"); do
  grep -q "$ROOT/" /proc/$pid/cmdline 2>/dev/null || { echo "停止其他目录的抓取服务 $pid"; kill -INT $pid; sleep 3; }
done

RECORD=$ROOT/records/mission_$(date +%Y%m%d_%H%M%S)
mkdir -p "$ROOT/records"
echo "记录目录: $RECORD"
exec python3 -u $ROOT/src/robotac_arm/scripts/robotac_full_task.py \
  --config $ROOT/src/robotac_arm/config/robotac_full_task.yaml \
  single-mission --execute \
  --station-root "$ROOT/navigation" \
  --station-script $ROOT/mission/station_goal.py \
  --model $ROOT/models/pen_yolo11s_detect.pt \
  --calibration $ROOT/calibration/stereo_calibration_active.yaml \
  --grid $ROOT/src/robotac_arm/config/dynamic_pen_grid_right_full.yaml \
  --handeye $ROOT/calibration/camera_to_right_arm.yaml \
  --grasp-profile $ROOT/calibration/right_screw_tcp_free_pitch_profile.json \
  --record-dir "$RECORD" "$@"
