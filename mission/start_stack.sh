#!/bin/bash
# 开机后启动定位导航栈（雷达、底盘桥接、TF、AMCL、Nav2）。已在运行的部分会跳过。
# 启动后需在 S 点给 AMCL 设初始位姿（RViz 2D Pose Estimate 或 /initialpose，协方差非零）。
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source /opt/ros/galactic/setup.bash
source /home/elephant/mercury_x1_ros2/install/setup.bash
export ROS_DOMAIN_ID=227 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=${CYCLONEDDS_URI:-file://$ROOT/navigation/cyclonedds.xml}
N=$ROOT/navigation; LOG=$ROOT/records/stack_logs; mkdir -p $LOG
start() {  # start <pgrep 模式> <日志名> <命令...>
  local pattern=$1 name=$2; shift 2
  if pgrep -f "$pattern" >/dev/null; then echo "[skip] $name 已在运行"; return; fi
  setsid nohup "$@" > $LOG/$name.log 2>&1 < /dev/null &
  echo "[start] $name pid $!"
}
start "[l]slidar_driver_node" lidar /home/elephant/mercury_x1_ros2/install/lslidar_driver_n10p/lib/lslidar_driver_n10p/lslidar_driver_node --ros-args --params-file $N/lidar.yaml
start "[e]ffective_base_bridge" base_bridge python3 -u $N/effective_base_bridge_calibrated.py
start "[o]dom_tf.py" odom_tf python3 -u $N/odom_tf.py
start "[s]tatic_transform_publisher 0.03 0 0.257" laser_tf ros2 run tf2_ros static_transform_publisher 0.03 0 0.257 0 0 0 base_footprint laser
start "[f]ixed_scan.py" fixed_scan python3 -u $N/fixed_scan.py
sleep 3
start "[n]av2_amcl/amcl" localization ros2 launch nav2_bringup localization_launch.py map:=$N/maps/field_20261201_v2.yaml params_file:=$N/new_map_navigation.yaml use_sim_time:=false autostart:=true
sleep 5
start "[n]av2_controller/controller_server" navigation ros2 launch $N/new_map_navigation_launch.py params_file:=$N/new_map_navigation.yaml use_sim_time:=false autostart:=true
echo "日志: $LOG；等日志出现 'Managed nodes are active' 后再设置初始位姿。"
