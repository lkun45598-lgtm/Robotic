# Robotic：Mercury X1 右臂单臂一键任务

任务：**起点 S → A 桌抓一支笔 → B 桌放下 → 返回 S**。雷达负责机器人定位导航，双目相机负责桌子和笔。

平台：大象机器人 Mercury X1（Jetson，ROS2 Galactic，Cyclone DDS），右臂 + 夹爪，头部 Argus 双目，lslidar N10P 雷达，Nav2（AMCL + RPP）。

## 目录

| 路径 | 内容 |
| --- | --- |
| `mission/run_single_mission.sh` | **一键任务入口** |
| `mission/go_station.sh` | 单独导航到 S/A/B |
| `mission/start_stack.sh` | 开机后启动定位导航栈（已运行的部分跳过） |
| `mission/station_goal.py` | 一个 Nav2 目标；可先直线后退；可预启动等 "go" |
| `src/robotac_arm/scripts/robotac_full_task.py` | 主程序：`single-mission`（编排）、`fast-grasp`（常驻抓取服务）、`right-transfer`（收臂/放笔） |
| `src/robotac_arm/scripts/dynamic_pen_pick.py` 等 | 机械臂运动、关节限位、网格（主程序依赖） |
| `src/robotac_camera/scripts/` | YOLO 识别笔（`pen_yolo.py`）、双目取流与三维（`stereo_calibrate.py`、`pen_detect.py`） |
| `src/robotac_arm/config/` | 主配置、右臂网格（转移姿态与关节限位） |
| `calibration/` | 双目标定、右臂手眼、抓取 TCP 模型（模型内校验三者 SHA256，勿单独修改） |
| `navigation/` | 底盘桥接、里程计 TF、雷达重采样、Nav2 参数与启动、地图、S/A/B 点位（`candidate_stations_localized_03.json`） |
| `models/pen_yolo11s_detect.pt` | 笔检测模型（YOLO11s，19 MB） |
| `records/`（运行生成） | 每轮 `mission_<时间>/mission.json`、常驻服务 `grasp_resident_<开机ID>/`、栈日志 |

脚本按自身位置找文件，放在任意目录都能运行；ROS 环境固定 source `/opt/ros/galactic` 与 `/home/elephant/mercury_x1_ros2/install`。
`config/*.yaml` 里残留的 `/home/elephant/robotac_records/...` 绝对路径是旧双臂流程与网格采集元数据，单臂流程不读取。

## 运行

```bash
cd /home/elephant/Robotic

# 1. 开机后：启动定位导航栈，在 S 点设置 AMCL 初始位姿
bash mission/start_stack.sh

# 2. 预热抓取服务（每次开机一次，约 25 s，不动机械臂和底盘）
bash mission/run_single_mission.sh --warm-only

# 3. 机器人在 S、右臂收拢、笔在 A 桌：一键任务
bash mission/run_single_mission.sh
```

| 情况 | 做法 |
| --- | --- |
| 从桌前出发 | 加 `--start-backoff` |
| 在 A 已夹住笔，从离开 A 继续 | 加 `--resume-pick-receipt records/mission_<时间>/pick_receipt.json` |
| A 点夹得太高/太低 | 加 `--grasp-lower-mm 5`（默认 3，越大越低；改值后首次运行自动重启服务并预热） |
| 单独开到某点 | `bash mission/go_station.sh S --backoff-m 0.3`（停在桌前加后退） |
| 停止常驻抓取服务 | `pkill -INT -f "robotac_full_task.py.*fast-grasp"` |
| 中途停止 | Ctrl-C：停臂、取消导航、零速 |

查看最近一轮：

```bash
M=$(ls -td records/mission_* | head -1); python3 -c "
import json;d=json.load(open('$M/mission.json'));print(d['state'],d.get('error'),round(d.get('total_s',0),1))
[print(s['stage'],round(s['elapsed_s'],1)) for s in d['stages']]"
```

## 流程

1. 常驻抓取服务（模型、相机、scipy 已加载）；冷启动时与 S→A 行驶重叠。
2. 导航到 A（最多 2 次）→ `pick`：识别笔 → 求解抓取关节 → 安全转移 → 悬停 → 接近 → 在抓取位全合爪、等 1.2 s → 抬起（最多 3 次）。
3. 收臂；相机看 A 桌原处，笔仍在 = 空夹，自动重抓。
4. 收臂期间预启动到 B 的导航；放行后直线后退 0.30 m 并直接导航到 B。
5. 放笔：悬停 → 下放 → 开爪 → 撤离 → 合爪 → 收臂；相机确认笔在 B。
6. 放笔期间预启动回 S 的导航；后退 0.30 m → 回 S。

## 已知问题

- **雷达驱动偶尔崩溃**（`lidar.log` 末尾 `corrupted size vs. prev_size`，厂家驱动内存错误），之后导航报 `"map" ... does not exist`。机器人别动，再运行 `bash mission/start_stack.sh` 即重启雷达。
- 原地转向受底盘桥接 0.45 rad/s 限制，回 S 转约 180° 需 ~7 s。
- 抓取重复性只在少量位置/朝向实测过；导航误差为 AMCL 地图内误差，不是外部实测。
