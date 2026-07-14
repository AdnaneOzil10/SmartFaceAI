class BlinkDetector:

    def __init__(self):
        self.EAR_THRESHOLD = 0.22

        self.counter = 0          # nombre de frames yeux fermés
        self.total_blinks = 0     # nombre total de clignements

    def update(self, ear):

        status = "Eyes Open"

        if ear < self.EAR_THRESHOLD:

            status = "Eyes Closed"
            self.counter += 1

        else:

            # Si les yeux étaient fermés pendant au moins 3 frames
            if self.counter >= 3:
                self.total_blinks += 1

            self.counter = 0

        return status