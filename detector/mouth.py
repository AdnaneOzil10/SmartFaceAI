from scipy.spatial import distance

# Mouth landmarks
UPPER_LIP = 13
LOWER_LIP = 14

LEFT_MOUTH = 78
RIGHT_MOUTH = 308


class MouthDetector:

    @staticmethod
    def mouth_aspect_ratio(face_landmarks, width, height):

        upper = face_landmarks.landmark[UPPER_LIP]
        lower = face_landmarks.landmark[LOWER_LIP]

        left = face_landmarks.landmark[LEFT_MOUTH]
        right = face_landmarks.landmark[RIGHT_MOUTH]

        upper_point = (upper.x * width, upper.y * height)
        lower_point = (lower.x * width, lower.y * height)

        left_point = (left.x * width, left.y * height)
        right_point = (right.x * width, right.y * height)

        vertical = distance.euclidean(upper_point, lower_point)
        horizontal = distance.euclidean(left_point, right_point)

        mar = vertical / horizontal

        return mar