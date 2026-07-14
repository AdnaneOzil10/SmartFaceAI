import cv2
import numpy as np


class HeadPoseDetector:

    def get_head_pose(self, face_landmarks, width, height):

        image_points = np.array([
            (face_landmarks.landmark[1].x * width, face_landmarks.landmark[1].y * height),      # Nose
            (face_landmarks.landmark[152].x * width, face_landmarks.landmark[152].y * height),  # Chin
            (face_landmarks.landmark[33].x * width, face_landmarks.landmark[33].y * height),    # Left eye
            (face_landmarks.landmark[263].x * width, face_landmarks.landmark[263].y * height),  # Right eye
            (face_landmarks.landmark[61].x * width, face_landmarks.landmark[61].y * height),    # Left mouth
            (face_landmarks.landmark[291].x * width, face_landmarks.landmark[291].y * height),  # Right mouth
        ], dtype="double")

        model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -63.6, -12.5),
            (-43.3, 32.7, -26),
            (43.3, 32.7, -26),
            (-28.9, -28.9, -24.1),
            (28.9, -28.9, -24.1)
        ])

        focal_length = width
        center = (width / 2, height / 2)

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")

        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            dist_coeffs
        )

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)

        pitch = angles[0]
        yaw = angles[1]
        roll = angles[2]

        return pitch, yaw, roll