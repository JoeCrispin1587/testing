'''import cv2
image= cv2.imread("image.png")
cv2.imshow("monkey",image)
cv2.waitKey(0)
cv2.destroyAllWindows()'''
import cv2

capture=cv2.videocapture(0)

while True:
    ret,frame = capture.read() 

