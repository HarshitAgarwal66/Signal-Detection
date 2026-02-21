#!/usr/bin/env python3
import rclpy
import asyncio
from rclpy.node import Node
# from signal_detection.msg import Signal
import cv2
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
from skimage.feature import blob_dog, blob_log, blob_doh
import imutils
import math
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from signal_detection.classification import training, getLabel
import cv2
import numpy as np
import requests
from ultralytics import YOLO

SIGNS = ["ERROR","STOP","TURN LEFT","TURN RIGHT","DO NOT TURN LEFT","DO NOT TURN RIGHT","ONE WAY","SPEED LIMIT","OTHER"]
SIGNAL = ["RED","YELLOW","GREEN","UNKNOWN"]
# --------------------------
# 1. Load YOLOv8 COCO model
# --------------------------
object_model = YOLO("yolov8s.pt")   # Detects cars, people, traffic lights, etc.

# --------------------------
# 2. Roboflow API settings for Road Signs
# --------------------------
API_URL = "https://detect.roboflow.com/traffic-sign-detection/1"   # example project endpoint
API_KEY = "YOUR_API_KEY_HERE"  # Replace with your Roboflow API key


# --------------------------
# 3. Traffic light color classifier
# --------------------------
class identify(Node):
    def __init__(self):
        super().__init__("Traffic_Light_Color_Classifier")
        self.image= np.array([[1,2,3],[4,5,6]],dtype='uint8')
        self.resized_image=np.stack((self.image,self.image,self.image),axis=-1)
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=3)
        self.model = training()
        self.pub = self.create_publisher(Signal, 'signalStatus', qos_profile)
        self.create_subscription(Image, "/camera/rgb/image_raw", self.callback, qos_profile)

    def callback(self,data):
        bridge = CvBridge()
        try:
            self.resized_image = bridge.imgmsg_to_cv2(data, desired_encoding="bgr8")

        except CvBridgeError as e:
            rclpy.logging(e)

        self.resized_image = cv2.resize(self.resized_image, (360, 640)) 

    def classify_light_color(self,crop_bgr):
        """Return Red / Yellow / Green based on dominant HSV color."""
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        red1 = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))
        red2 = cv2.inRange(hsv, (160, 100, 100), (180, 255, 255))
        red = cv2.bitwise_or(red1, red2)
        yellow = cv2.inRange(hsv, (15, 100, 100), (35, 255, 255))
        green = cv2.inRange(hsv, (40, 50, 50), (90, 255, 255))
        counts = {
        "Red": cv2.countNonZero(red),
        "Yellow": cv2.countNonZero(yellow),
        "Green": cv2.countNonZero(green),
        }
        color = max(counts, key=counts.get)
        if counts[color] < 20:
            return "Unknown"
        return color


# --------------------------
# 4. Detect traffic lights + vehicles using YOLOv8
# --------------------------
    async def detect_objects(self,frame):
        results = object_model(frame, verbose=False)
        detections = []
        for box in results[0].boxes:
            cls = int(box.cls[0])
            label = object_model.model.names[cls]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label == "traffic light":
                crop = frame[y1:y2, x1:x2]
                color = self.classify_light_color(crop)
                # label_text = f"{color} Light ({conf:.2f})"
                label_text = f"{color}"
                color_map = {"Red": (0,0,255), "Yellow": (0,255,255), "Green": (0,255,0), "Unknown": (255,255,255)}
                cv2.rectangle(frame, (x1, y1), (x2, y2), color_map[color], 2)
                # cv2.putText(frame, label_text, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_map[color], 2)
                detections.append((label_text, (x1, y1, x2, y2)))

            # elif label in ["car", "person", "bus", "truck", "bicycle"]:
            #     cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            #     cv2.putText(frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            #     detections.append((label, (x1, y1, x2, y2)))
        return frame, detections


# --------------------------
# 5. Detect road signs using Roboflow API
# --------------------------
    async def detect_road_signs(self,frame):
        _, img_encoded = cv2.imencode(".jpg", frame)
        response = requests.post(
        API_URL, params={"api_key": API_KEY, "confidence": 30},
        files={"file": ("frame.jpg", img_encoded.tobytes(), "image/jpeg")},
        )
        if response.status_code != 200:
            return frame, []
        preds = response.json().get("predictions", [])
        detections = []
        for pred in preds:
            x, y, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
            label, conf = pred["class"], pred["confidence"]
            x1, y1, x2, y2 = int(x - w/2), int(y - h/2), int(x + w/2), int(y + h/2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255,0,0), 2)
            # cv2.putText(frame, f"{label} ({conf:.2f})", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
            detections.append((label, (x1, y1, x2, y2)))
        return frame, detections

    async def run_async(self,frame):
        task1 = asyncio.create_task(self.detect_objects(frame))
        task2 = asyncio.create_task(self.detect_road_signs(frame))
        done, pending = await asyncio.wait([task1, task2], return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            cv2.imshow("Smart Road Scene Detection", frame)
            frame, detections = task.result()
            if detections and len(detections) > 0:
                flag = Signal()
                sign = detections[0][0]
                if sign in SIGNAL:
                    sign_type = SIGNAL.index(sign)
                    flag.status = 1
                    flag.sign_type = sign_type
                    flag.sign = sign
                    self.pub.publish(flag)
                    print(sign)
                elif sign in SIGNS:
                    sign_type = SIGNS.index(sign)
                    flag.status = 0
                    flag.sign_type = sign_type
                    flag.sign = sign
                    self.pub.publish(flag)
                    print(sign)
                

                # Optionally cancel the other task
        for task in pending:
            task.cancel()

# --------------------------
# 6. Main entry
# --------------------------
    async def run_detection(self,source=0):
        """Run on video stream or image."""
        if isinstance(source, str) and source.lower().endswith((".jpg", ".png", ".jpeg"), ".avi"):
            frame = cv2.imread(source)
            await self.run_async(frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            cap = cv2.VideoCapture(source)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                await self.run_async(frame)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC
                    break
            cap.release()
            cv2.destroyAllWindows()

def main():
    rclpy.init()
    obj = identify()
    obj.run_detection('/home/ros_user/ros2_ws/src/signal_detection/model/MV_1049.avi')  # webcam
if __name__ == "__main__":
    main()