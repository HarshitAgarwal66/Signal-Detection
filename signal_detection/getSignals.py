#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from signal_detection.msg import Signal  # Adjust to your actual message name if needed
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu
import math
import time
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

PI = 3.141592
SIGNS = ["ERROR", "STOP", "TURN LEFT", "TURN RIGHT", "DO NOT TURN LEFT", "DO NOT TURN RIGHT",
         "ONE WAY", "SPEED LIMIT", "OTHER"]

class SignalMovement(Node):
    def __init__(self):
        super().__init__('subscribe_signal')
        self.ix = 0
        self.iy = 0
        self.ivx = 0
        self.ivy = 0
        self.angle = 1

        # Publisher for cmd_vel
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=3
        )
        self.vm = self.create_publisher(Twist, 'cmd_vel', qos_profile)

        # Subscriber for imu data (if needed)
        self.create_subscription(Imu, 'imu', self.imu_callback, qos_profile)

        # Subscriber for signalStatus topic
        self.create_subscription(Signal, 'signalStatus', self.move_callback, qos_profile)

    def imu_callback(self, msg):
        self.ix = msg.orientation.x
        self.iy = msg.orientation.y
        self.ivx = msg.linear_acceleration.x
        self.ivy = msg.linear_acceleration.y

    def linear_move(self):
        vp = Twist()
        vp.linear.x = 5.0
        vp.linear.y = 5.0
        self.vm.publish(vp)

    def rotate(self, t, direction):
        vp = Twist()
        speed = 2 * 36 * (PI / 360)
        if direction == 0:
            speed = -speed
        angle = 2 * t * (PI / 360)

        start_time = self.get_clock().now().seconds_nanoseconds()[0]
        current_angle = 0.0
        vp.angular.z = speed

        while current_angle < angle:
            self.vm.publish(vp)
            now = self.get_clock().now().seconds_nanoseconds()[0]
            current_angle = (now - start_time) * abs(speed)
        
        vp.angular.z = 0.0
        self.vm.publish(vp)

    def stop(self):
        vp = Twist()
        self.vm.publish(vp)

    def speed_limit(self):
        vp = Twist()
        if self.ivx != 0:
            vp.linear.x = 2.0
        else:
            vp.linear.y = 2.0
        self.vm.publish(vp)

    def move_callback(self, request):
        sign = request.sign
        self.get_logger().info(f'Received sign: {sign}')

        if sign == "STOP":
            self.stop()
        elif sign == "SPEED LIMIT":
            self.speed_limit()
        elif sign == "TURN LEFT":
            self.rotate(90, -1)
        elif sign == "TURN RIGHT":
            self.rotate(90, 0)

        # Wait for some time before moving forward again
        time.sleep(20)
        self.linear_move()

def main(args=None):
    rclpy.init(args=args)
    node = SignalMovement()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
