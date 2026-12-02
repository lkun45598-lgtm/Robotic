"""One NavigateToPose goal to station S/A/B; keep localization and report the stop."""
import argparse
import json
import math
import time
from pathlib import Path
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import Buffer, TransformListener

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--station', choices=['S', 'A', 'B'], required=True)
parser.add_argument('--run', required=True)
parser.add_argument('--wait-go', action='store_true',
                    help='Initialise first, then start only after a "go" line on stdin (EOF = abort)')
parser.add_argument('--backoff-m', type=float, default=0.0, help='Reverse straight this far before the goal')
parser.add_argument('--backoff-speed', type=float, default=0.15)
args = parser.parse_args()
import select
import sys
folder = args.root / 'goals' / args.run
folder.mkdir(parents=True, exist_ok=False)
target = json.loads((args.root / 'candidate_stations_localized_03.json').read_text())['points'][args.station]['pose']
rclpy.init()
node = rclpy.create_node('formal_goal_' + args.run)
client = ActionClient(node, NavigateToPose, '/navigate_to_pose')
zeros = node.create_publisher(Twist, '/checked_base_cmd', 10)
buffer = Buffer()
listener = TransformListener(buffer, node)
odoms = []
track = (folder / 'trace.jsonl').open('x')
node.create_subscription(Odometry, '/odom', lambda m: odoms.append(
    (time.monotonic(), [m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z])),
    qos_profile_sensor_data)


def pose():
    t = buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time()).transform
    return [t.translation.x, t.translation.y,
            math.remainder(2 * math.atan2(t.rotation.z, t.rotation.w), 2 * math.pi)]


def stopped(n):
    recent = odoms[-n:]
    return len(recent) == n and all(abs(v[0]) < .005 and abs(v[1]) < .005 and abs(v[2]) < .015
                                    for _, v in recent)


last_write = 0.
def step():
    global last_write
    rclpy.spin_once(node, timeout_sec=.03)
    if time.monotonic() - last_write > .2 and odoms:
        try:
            track.write(json.dumps({'time': time.time(), 'pose': pose(), 'velocity': odoms[-1][1]}) + '\n')
            last_write = time.monotonic()
        except Exception:
            pass


output = {'station': args.station, 'target': target, 'timeout_s': 65}
handle = future_result = None
try:
    until = time.monotonic() + 5
    while time.monotonic() < until and not (odoms and buffer.can_transform('map', 'base_footprint', rclpy.time.Time())):
        step()
    assert client.wait_for_server(timeout_sec=5), 'Navigation action unavailable'
    if args.wait_go:
        print(json.dumps({'state': 'ready'}), flush=True)
        while True:
            step()
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if line.strip() == 'go':
                    break
                raise RuntimeError('Aborted before start')
    output['initial_pose'] = pose()
    if args.backoff_m > 0:
        # Straight reverse away from the table before Nav2 turns in place; Nav2 takes over directly.
        reverse = Twist()
        reverse.linear.x = -args.backoff_speed
        travelled, last, tick = 0., odoms[-1][0], time.monotonic()
        while travelled < args.backoff_m and time.monotonic() < tick + args.backoff_m / args.backoff_speed + 4:
            zeros.publish(reverse)
            step()
            now, v = odoms[-1]
            travelled += abs(v[0]) * (now - last)
            last = now
        output['backoff'] = {'travelled_m': travelled, 'wall_s': time.monotonic() - tick}
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = 'map'
    goal.pose.header.stamp = node.get_clock().now().to_msg()
    goal.pose.pose.position.x, goal.pose.pose.position.y = map(float, target[:2])
    goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(target[2] / 2), math.cos(target[2] / 2)
    future = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, future, timeout_sec=6)
    handle = future.result() if future.done() else None
    if not (handle and handle.accepted):
        raise RuntimeError('Goal rejected or acceptance timed out')
    future_result = handle.get_result_async()
    started = time.monotonic()
    while not future_result.done() and time.monotonic() - started < 65:
        step()
    output['elapsed_s'] = time.monotonic() - started
    if not future_result.done():
        raise TimeoutError('Goal did not complete within 65 seconds')
    output['status'] = future_result.result().status
except BaseException as exc:
    output['error'] = repr(exc)
finally:
    if handle is not None and (future_result is None or not future_result.done()):
        cancel = handle.cancel_goal_async()
        rclpy.spin_until_future_complete(node, cancel, timeout_sec=3)
    # Send zeros until the base reports stopped (normally a few hundred ms after Nav2 finishes).
    until = time.monotonic() + 3
    while time.monotonic() < until:
        step()
        zeros.publish(Twist())
        if stopped(5):
            break
    output['stop_verified'] = stopped(5)
    try:
        output['final_pose'] = pose()
        output['map_position_error_m'] = math.hypot(output['final_pose'][0] - target[0], output['final_pose'][1] - target[1])
        output['yaw_error_rad'] = math.remainder(output['final_pose'][2] - target[2], 2 * math.pi)
    except Exception as exc:
        output['final_pose_error'] = repr(exc)
    output['passed'] = (output.get('status') == 4 and output['stop_verified'] and 'error' not in output
                        and output.get('map_position_error_m', 1) < .1)
    (folder / 'result.json').write_text(json.dumps(output, indent=2))
    track.close()
    print(json.dumps(output), flush=True)
    client.destroy()
    node.destroy_node()
    rclpy.shutdown()
if not output['passed']:
    raise SystemExit(2)
