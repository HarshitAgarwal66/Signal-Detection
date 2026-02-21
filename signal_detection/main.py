#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from signal_detection.msg import Signal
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
from classification import training, getLabel

SIGNS = ["ERROR","STOP","TURN LEFT","TURN RIGHT","DO NOT TURN LEFT","DO NOT TURN RIGHT",
         "ONE WAY","SPEED LIMIT","OTHER"]

class camera_1(Node):

  def __init__(self):
    super().__init__('publish_signal')
    self.image= np.array([[1,2,3],[4,5,6]],dtype='uint8')
    self.resized_image=np.stack((self.image,self.image,self.image),axis=-1)
    qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=3
        )
    self.model = training()
    self.pub = self.create_publisher(Signal, 'signalStatus', qos_profile)
    self.create_subscription(Image, "/camera/rgb/image_raw", self.callback, qos_profile)
  
  def callback(self,data):
    bridge = CvBridge()

    try:
      cv_image = bridge.imgmsg_to_cv2(data, desired_encoding="bgr8")
      self.resized_image = bridge.imgmsg_to_cv2(data, desired_encoding="bgr8")

    except CvBridgeError as e:
      rospy.logerr(e)

    self.resized_image = cv2.resize(self.resized_image, (360, 640)) 

### Preprocess image
    def constrastLimit(image):
        print(type(image))
        print(image)
        img_hist_equalized = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        channels = list(cv2.split(img_hist_equalized))
        channels[0] = cv2.equalizeHist(channels[0])
        img_hist_equalized = cv2.merge(channels)
        img_hist_equalized = cv2.cvtColor(img_hist_equalized, cv2.COLOR_YCrCb2BGR)
        return img_hist_equalized

    def LaplacianOfGaussian(image):
        LoG_image = cv2.GaussianBlur(image, (3,3), 0)           # paramter 
        gray = cv2.cvtColor( LoG_image, cv2.COLOR_BGR2GRAY)
        LoG_image = cv2.Laplacian( gray, cv2.CV_8U,3,3,2)       # parameter
        LoG_image = cv2.convertScaleAbs(LoG_image)
        return LoG_image
    
    def binarization(image):
        thresh = cv2.threshold(image,32,255,cv2.THRESH_BINARY)[1]
        #thresh = cv2.adaptiveThreshold(image,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,11,2)
        return thresh

    def preprocess_image(image):
        image = constrastLimit(image)
        image = LaplacianOfGaussian(image)
        image = binarization(image)
        return image

    # Find Signs
    def removeSmallComponents(image):
        #find all your connected components (white blobs in your image)
        nb_components, output, stats, centroids = cv2.connectedComponentsWithStats(image, connectivity=8)
        sizes = stats[1:, -1]; nb_components = nb_components - 1
        threshold=127
        img2 = np.zeros((output.shape),dtype = np.uint8)
        #for every component in the image, you keep it only if it's above threshold
        for i in range(0, nb_components):
            if sizes[i] >= threshold:
                img2[output == i + 1] = 255
        return img2

    def findContour(image):
        #find contours in the thresholded image
        cnts = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE    )
        cnts = cnts[0] if imutils.is_cv2() else cnts[1]
        return cnts

    def contourIsSign(perimeter, centroid, threshold):
        #  perimeter, centroid, threshold
        # # Compute signature of contour
        result=[]
        for p in perimeter:
            p = p[0]
            distance = sqrt((p[0] - centroid[0])**2 + (p[1] - centroid[1])**2)
            result.append(distance)
        max_value = max(result)
        signature = [float(dist) / max_value for dist in result ]
        # Check signature of contour.
        temp = sum((1 - s) for s in signature)
        temp = temp / len(signature)
        if temp < threshold: # is  the sign
            return True, max_value + 2
        else:                 # is not the sign
            return False, max_value + 2

    #crop sign 
    def cropContour(image, center, max_distance):
        width = image.shape[1]
        height = image.shape[0]
        top = max([int(center[0] - max_distance), 0])
        bottom = min([int(center[0] + max_distance + 1), height-1])
        left = max([int(center[1] - max_distance), 0])
        right = min([int(center[1] + max_distance+1), width-1])
        print(left, right, top, bottom)
        return image[left:right, top:bottom]

    def cropSign(image, coordinate):
        width = image.shape[1]
        height = image.shape[0]
        top = max([int(coordinate[0][1]), 0])
        bottom = min([int(coordinate[1][1]), height-1])
        left = max([int(coordinate[0][0]), 0])
        right = min([int(coordinate[1][0]), width-1])
        #print(top,left,bottom,right)
        return image[top:bottom,left:right]


    def findLargestSign(image, contours, threshold, distance_theshold):
        max_distance = 0
        coordinate = None
        sign = None
        for c in contours:
            c = c.astype(np.int32)
            if len(c)>0:
                M = cv2.moments(c)
                if M["m00"] == 0:
                    continue
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                is_sign, distance = contourIsSign(c, [cX, cY], 1-threshold)
                if is_sign and distance > max_distance and distance > distance_theshold:
                    max_distance = distance
                    coordinate = np.reshape(c, [-1,2])
                    left, top = np.amin(coordinate, axis=0)
                    right, bottom = np.amax(coordinate, axis = 0)
                    coordinate = [(left-2,top-2),(right+3,bottom+1)]
                    sign = cropSign(image,coordinate)
        return sign, coordinate

    def localization(self,image):
        original_image = image
        binary_image = preprocess_image(image)

        binary_image = removeSmallComponents(binary_image)

        binary_image = cv2.bitwise_and(binary_image,binary_image, mask=remove_other_color(image))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary_image1 = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
        contours1, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        contours = findContour(binary_image)
        sign, coordinate = findLargestSign(original_image, contours1, 127, 15)
        text = ""
        sign_type = -1
        i = 0

        if sign is not None:
            sign_type = getLabel(self.model, sign)
            sign_type = sign_type if sign_type <= 8 else 8
            text = SIGNS[sign_type]
            flag=Signal()
            flag.status=1
            flag.sign_type=sign_type
            flag.sign=sign_type
            self.pub.publish(flag)
            print(sign_type)
        return coordinate, original_image, sign_type, text

    def remove_other_color(img):
        frame = cv2.GaussianBlur(img, (3,3), 0) 
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # define range of blue color in HSV
        lower_blue = np.array([100,128,0])
        upper_blue = np.array([215,255,255])
        # Threshold the HSV image to get only blue colors
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        lower_white = np.array([0,0,128], dtype=np.uint8)
        upper_white = np.array([255,255,255], dtype=np.uint8)
        # Threshold the HSV image to get only blue colors
        mask_white = cv2.inRange(hsv, lower_white, upper_white)

        lower_black = np.array([0,0,0], dtype=np.uint8)
        upper_black = np.array([170,150,50], dtype=np.uint8)
        mask_black = cv2.inRange(hsv, lower_black, upper_black)

        mask_1 = cv2.bitwise_or(mask_blue, mask_white)
        mask = cv2.bitwise_or(mask_1, mask_black)
        return mask

    def main(self,frame):
        current_sign=None
        while True:
            width = frame.shape[1]
            height = frame.shape[0]
            count=0
        # frame = cv2.resize(frame, (640,480))

            coordinate, image, sign_type, text = self.localization(frame)
            if coordinate is not None:
                cv2.rectangle(image, coordinate[0],coordinate[1], (255, 255, 255), 1)
            print("Sign:{}".format(sign_type))
            if sign_type > 0 and (not current_sign or sign_type != current_sign):
                current_sign = sign_type
                current_text = text
                top = int(coordinate[0][1]*1.05)
                left = int(coordinate[0][0]*1.05)
                bottom = int(coordinate[1][1]*0.95)
                right = int(coordinate[1][0]*0.95)

                position = [count, sign_type if sign_type <= 8 else 8, coordinate[0][0], coordinate[0][1], coordinate[1][0], coordinate[1][1]]
                # cv2.rectangle(image, coordinate[0],coordinate[1], (0, 255, 0), 1)
                # font = cv2.FONT_HERSHEY_PLAIN
                # cv2.putText(image,text,(coordinate[0][0], coordinate[0][1] -15), font, 1,(0,0,255),2,cv2.LINE_4)

                tl = [left, top]
                br = [right,bottom]
                print(tl, br)
                current_size = math.sqrt(math.pow((tl[0]-br[0]),2) + math.pow((tl[1]-br[1]),2))
                roi = frame[tl[1]:br[1], tl[0]:br[0]]
                roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

                roiHist = cv2.calcHist([roi], [0], None, [16], [0, 180])
                roiHist = cv2.normalize(roiHist, roiHist, 0, 255, cv2.NORM_MINMAX)
                roiBox = (tl[0], tl[1], br[0], br[1])

            elif current_sign:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                backProj = cv2.calcBackProject([hsv], [0], roiHist, [0, 180], 1)

                (r, roiBox) = cv2.CamShift(backProj, roiBox, termination)
                pts = np.int0(cv2.boxPoints(r))
                s = pts.sum(axis = 1)
                tl = pts[np.argmin(s)]
                br = pts[np.argmax(s)]
                size = math.sqrt(pow((tl[0]-br[0]),2) +pow((tl[1]-br[1]),2))
                print(size)

                if current_size < 1 or size < 1 or size / current_size > 30 or math.fabs((tl[0]-br[0])/(tl[1]-br[1])) > 2 or math.fabs((tl[0]-br[0])/(tl[1]-br[1])) < 0.5:
                    current_sign = None
                    print("Stop tracking")
                else:
                    current_size = size

            # if sign_type > 0:
            #     top = int(coordinate[0][1])
            #     left = int(coordinate[0][0])
            #     bottom = int(coordinate[1][1])
            #     right = int(coordinate[1][0])

            #     position = [count, sign_type if sign_type <= 8 else 8, left, top, right, bottom]
            #     cv2.rectangle(image, coordinate[0],coordinate[1], (0, 255, 0), 1)
            #     font = cv2.FONT_HERSHEY_PLAIN
            #     cv2.putText(image,text,(coordinate[0][0], coordinate[0][1] -15), font, 1,(0,0,255),2,cv2.LINE_4)
            # elif current_sign:
            #     position = [count, sign_type if sign_type <= 8 else 8, tl[0], tl[1], br[0], br[1]]
            #     cv2.rectangle(image, (tl[0], tl[1]),(br[0], br[1]), (0, 255, 0), 1)
            #     font = cv2.FONT_HERSHEY_PLAIN
            #     cv2.putText(image,current_text,(tl[0], tl[1] -15), font, 1,(0,0,255),2,cv2.LINE_4)

            if current_sign:
                sign_count += 1
                coordinate.append(position)
        return 


if __name__ == '__main__':
    obj=camera_1()
    while True:
        try:
            obj.main(obj.resized_image)
            rclpy.spin()
        except KeyboardInterrupt:
            rclpy.loginfo("Shutting down")
            cv2.destroyAllWindows()
            break