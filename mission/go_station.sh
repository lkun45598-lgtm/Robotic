#!/bin/bash
# 单独导航到一个点位：bash go_station.sh S|A|B [--backoff-m 0.3]
# 停在桌前时加 --backoff-m 0.3，先直线后退再转向。Ctrl-C 取消目标并零速。
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source /opt/ros/galactic/setup.bash
source /home/elephant/mercury_x1_ros2/install/setup.bash
export ROS_DOMAIN_ID=227 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=${CYCLONEDDS_URI:-file://$ROOT/navigation/cyclonedds.xml}
STATION=${1:?用法: bash go_station.sh S|A|B [--backoff-m 0.3]}
shift
exec python3 -u $ROOT/mission/station_goal.py --root $ROOT/navigation \
  --station "$STATION" --run manual_${STATION}_$(date +%Y%m%d_%H%M%S) "$@"
