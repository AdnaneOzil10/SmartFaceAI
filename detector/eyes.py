from scipy.spatial import distance

# Landmarks des yeux
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


class EyeDetector:

    @staticmethod
    def eye_aspect_ratio(eye):
        A = distance.euclidean(eye[1], eye[5])
        B = distance.euclidean(eye[2], eye[4])
        C = distance.euclidean(eye[0], eye[3])

        return (A + B) / (2.0 * C)

    @staticmethod
    def get_eye_points(face_landmarks, indices, width, height):
        points = []

        for idx in indices:
            landmark = face_landmarks.landmark[idx]
            points.append((landmark.x * width, landmark.y * height))

        return points