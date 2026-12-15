import pandas as pd
import numpy as np

class LapState:
    def __init__(self, lap_number, lap_data):
        self.lap_number = lap_number
        self.lap_data = lap_data

    # creating longitudinal state for each lap
    # deceleration, acceleration, and constant speed

    # creating cornering state for each lap
    # straight, corner entry, corner exit, and apex

    # proposed method to detect states based on lap data

    # apex detection method
    # various methods but we can use

    # dzielić na szybkei wolne i średnie zakręty pod względem prędkości i przyspieszenia

    def detect_states(self, data):
        data = data.copy()
        r_rate = data["turning_radius_rate"]

        data["entry_detection"] = r_rate < -20

        data["mid_detection"] = (
            (r_rate > -20) & (r_rate < 20)
        )

        data["exit_detection"] = r_rate > 20

        return data
