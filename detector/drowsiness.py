import time

class DrowsinessDetector:

    def __init__(self):
        self.start_closed = None
        self.sleep_threshold = 2.0  # secondes

    def update(self, eyes_closed):

        if eyes_closed:

            if self.start_closed is None:
                self.start_closed = time.time()

            elapsed = time.time() - self.start_closed

            if elapsed >= self.sleep_threshold:
                return True, elapsed

            return False, elapsed

        else:
            self.start_closed = None
            return False, 0