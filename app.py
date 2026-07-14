import cv2
import mediapipe as mp

from detector.camera import Camera
from detector.face_mesh import FaceMeshDetector
from detector.eyes import EyeDetector, LEFT_EYE, RIGHT_EYE
from detector.blink import BlinkDetector
from detector.drowsiness import DrowsinessDetector
from detector.alarm import Alarm
from detector.mouth import MouthDetector
from detector.emotion import EmotionDetector

# ==========================================
# Initialisation
# ==========================================
camera = Camera()
face_detector = FaceMeshDetector()
blink_detector = BlinkDetector()
drowsiness_detector = DrowsinessDetector()
alarm = Alarm()
emotion_detector = EmotionDetector()

mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

# ==========================================
# Boucle principale
# ==========================================
while True:

    success, frame = camera.read()

    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_detector.process(rgb)

    # Emotion (1 fois par seconde grâce au cache)
    emotion = emotion_detector.detect(frame)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
            )

            h, w, _ = frame.shape

            # ==========================
            # Eyes
            # ==========================
            left_eye = EyeDetector.get_eye_points(
                face_landmarks,
                LEFT_EYE,
                w,
                h
            )

            right_eye = EyeDetector.get_eye_points(
                face_landmarks,
                RIGHT_EYE,
                w,
                h
            )

            left_ear = EyeDetector.eye_aspect_ratio(left_eye)
            right_ear = EyeDetector.eye_aspect_ratio(right_eye)

            ear = (left_ear + right_ear) / 2

            status = blink_detector.update(ear)

            eyes_closed = status == "Eyes Closed"

            sleep_detected, duration = drowsiness_detector.update(
                eyes_closed
            )

            # ==========================
            # Mouth
            # ==========================
            mar = MouthDetector.mouth_aspect_ratio(
                face_landmarks,
                w,
                h
            )

            yawning = mar > 0.60

            # ==========================
            # Colors
            # ==========================
            color = (0, 255, 0)

            if eyes_closed:
                color = (0, 0, 255)

            # ==========================
            # Display
            # ==========================

            cv2.putText(
                frame,
                f"EAR : {ear:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                frame,
                status,
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Blinks : {blink_detector.total_blinks}",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,255,0),
                2
            )

            cv2.putText(
                frame,
                f"Closed : {duration:.1f}s",
                (20,145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,255,255),
                2
            )

            cv2.putText(
                frame,
                f"MAR : {mar:.2f}",
                (20,180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,255,255),
                2
            )

            cv2.putText(
                frame,
                f"Emotion : {emotion}",
                (20,215),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,255),
                2
            )

            # ==========================
            # Yawning
            # ==========================

            if yawning:

                cv2.putText(
                    frame,
                    "YAWNING DETECTED",
                    (20,260),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,255),
                    3
                )

            # ==========================
            # Drowsiness
            # ==========================

            if sleep_detected:

                alarm.play()

                cv2.rectangle(
                    frame,
                    (0,0),
                    (frame.shape[1], frame.shape[0]),
                    (0,0,255),
                    8
                )

                cv2.putText(
                    frame,
                    "DROWSINESS DETECTED!",
                    (20,320),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,0,255),
                    3
                )

                cv2.putText(
                    frame,
                    "WAKE UP!",
                    (20,370),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0,255,255),
                    3
                )

    cv2.imshow("SmartFaceAI", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()