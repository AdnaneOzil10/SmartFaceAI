from playsound import playsound
import threading


class Alarm:

    def __init__(self):
        self.is_playing = False

    def play(self):

        if self.is_playing:
            return

        self.is_playing = True

        def sound():
            playsound("assets/alarm.wav")
            self.is_playing = False

        threading.Thread(target=sound, daemon=True).start()