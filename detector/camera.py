import cv2


class Camera:

    def __init__(self):

        self.cap = cv2.VideoCapture(0)

    def read(self):

        success, frame = self.cap.read()

        if success:
            frame = cv2.flip(frame, 1)

        return success, frame

    def release(self):

        self.cap.release()