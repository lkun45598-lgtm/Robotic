import rclpy,time,math,struct,functools,operator,json
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from sensor_msgs.msg import BatteryState
from pymycobot import ChassisControl
rclpy.init();n=Node('field_base_bridge')
c=ChassisControl('/dev/wheeltec_controller',115200)
c._serial_port.timeout=.01
pub=n.create_publisher(Odometry,'/odom',10)
power_pub=n.create_publisher(BatteryState,'/base_battery',10)
max_linear=float(n.declare_parameter('max_linear_m_s',.30).value)
max_angular=float(n.declare_parameter('max_angular_rad_s',.45).value)
linear_accel=float(n.declare_parameter('linear_acceleration_m_s2',.45).value)
angular_accel=float(n.declare_parameter('angular_acceleration_rad_s2',.90).value)
buf=bytearray();x=y=heading=0.;vx=vy=wz=0.;last=time.monotonic();last_command=0.;command=[0.,0.]
applied=[0.,0.];last_feedback=0.;voltage=None
def write(v,w):
 a=bytearray([0x7b,0,0])+struct.pack('>hhh',round(v*1000),0,round(w*1000))
 a.append(functools.reduce(operator.xor,a,0));a.append(0x7d)
 c._serial_port.write(a)
def cmd(m):
 global command,last_command
 command=[max(-max_linear,min(max_linear,m.linear.x)),max(-max_angular,min(max_angular,m.angular.z))]
 last_command=time.monotonic()
n.create_subscription(Twist,'/checked_base_cmd',cmd,10)
def tick():
 global buf,x,y,heading,vx,vy,wz,last,last_feedback,voltage,applied
 now=time.monotonic();dt=now-last;last=now
 buf.extend(c._serial_port.read(max(1,c._serial_port.in_waiting)))
 while len(buf)>=24:
  if buf[0]!=0x7b:del buf[0];continue
  p=buf[:24]
  if p[23]!=0x7d or functools.reduce(operator.xor,p[:22],0)!=p[22]:del buf[0];continue
  vx,vy,wz=[a/1000. for a in struct.unpack('>hhh',p[2:8])];wz*=0.9589557655476505
  voltage=struct.unpack('>H',p[20:22])[0]/1000.;last_feedback=now;del buf[:24]
 fresh=now-last_feedback<.4
 if fresh:
  heading+=wz*dt
  x+=(vx*math.cos(heading)-vy*math.sin(heading))*dt
  y+=(vx*math.sin(heading)+vy*math.cos(heading))*dt
 m=Odometry();m.header.stamp=n.get_clock().now().to_msg();m.header.frame_id='odom';m.child_frame_id='base_footprint'
 m.pose.pose.position.x=x;m.pose.pose.position.y=y
 m.pose.pose.orientation.z=math.sin(heading/2);m.pose.pose.orientation.w=math.cos(heading/2)
 m.twist.twist.linear.x=vx;m.twist.twist.linear.y=vy;m.twist.twist.angular.z=wz
 if fresh:pub.publish(m)
 if fresh and voltage is not None:
  battery=BatteryState();battery.header=m.header;battery.voltage=float(voltage);power_pub.publish(battery)
 if now-last_command>=.5 or now-last_feedback>=.4 or command==[0.,0.]:
  applied=[0.,0.]
 else:
  for i,acceleration in enumerate([linear_accel,angular_accel]):
   step=acceleration*min(max(dt,0.),.15)
   applied[i]+=max(-step,min(step,command[i]-applied[i]))
 write(*applied)
n.create_timer(.05,tick)
try:rclpy.spin(n)
finally:
 c.stop();c.close();n.destroy_node();rclpy.shutdown()
