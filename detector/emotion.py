from deepface import DeepFace
import time


class EmotionDetector:

    def __init__(self):
        self.last_time = 0
        self.current_emotion = "..."
        self.interval = 1.0  # analyse chaque 1 seconde

    def detect(self, frame):

        now = time.time()

        if now - self.last_time < self.interval:
            return self.current_emotion

        self.last_time = now

        try:
            result = DeepFace.analyze(
                frame,
                actions=["emotion"],
                enforce_detection=False,
                silent=True
            )

            if isinstance(result, list):
                result = result[0]

            self.current_emotion = result["dominant_emotion"]

        except Exception:
            pass

        return self.current_emotion