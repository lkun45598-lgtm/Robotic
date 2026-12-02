"""Resample variable-length lidar scans onto a fixed angular grid for SLAM."""
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist


class FixedScan(Node):
    def __init__(self):
        super().__init__('fixed_scan_adapter')
        self.publisher=self.create_publisher(LaserScan,'/scan_fixed',qos_profile_sensor_data)
        self.mapping_publisher=self.create_publisher(LaserScan,'/scan_mapping',qos_profile_sensor_data)
        self.last_motion=time.monotonic()
        self.create_subscription(Twist,'/checked_base_cmd',self.command,10)
        self.create_subscription(LaserScan,'/scan',self.receive,qos_profile_sensor_data)
        self.count=528
        self.angle=np.arange(self.count)*(2*math.pi/self.count)

    def command(self,message):
        if max(abs(message.linear.x),abs(message.linear.y),abs(message.angular.z))>.001:
            self.last_motion=time.monotonic()

    def receive(self,message):
        source=message.angle_min+np.arange(len(message.ranges))*message.angle_increment
        values=np.asarray(message.ranges,dtype=float)
        values[~np.isfinite(values)]=np.nan
        source=np.append(source,source[0]+2*math.pi)
        values=np.append(values,values[0])
        target=np.interp(self.angle,source,values,left=np.nan,right=np.nan)
        output=LaserScan()
        output.header=message.header
        output.angle_min=float(self.angle[0])
        output.angle_max=float(self.angle[-1])
        output.angle_increment=float(2*math.pi/self.count)
        output.scan_time=message.scan_time
        output.time_increment=float(message.time_increment*(len(message.ranges)-1)/(self.count-1))
        output.range_min=message.range_min
        output.range_max=message.range_max
        output.ranges=[float(v) if math.isfinite(v) else math.inf for v in target]
        self.publisher.publish(output)
        if time.monotonic()-self.last_motion>.5:
            self.mapping_publisher.publish(output)


if __name__=='__main__':
    rclpy.init();node=FixedScan()
    try:rclpy.spin(node)
    finally:node.destroy_node();rclpy.shutdown()
