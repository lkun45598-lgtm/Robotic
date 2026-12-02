import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
rclpy.init()
n=Node('field_odom_tf')
b=TransformBroadcaster(n)
def cb(m):
 t=TransformStamped();t.header=m.header;t.child_frame_id=m.child_frame_id
 t.transform.translation.x=m.pose.pose.position.x
 t.transform.translation.y=m.pose.pose.position.y
 t.transform.translation.z=m.pose.pose.position.z
 t.transform.rotation=m.pose.pose.orientation
 b.sendTransform(t)
n.create_subscription(Odometry,'/odom',cb,20)
rclpy.spin(n)
