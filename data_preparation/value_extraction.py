from curses import window

import pandas as pd
import numpy as np
from pyproj import Transformer
from scipy.signal import savgol_filter


class DataExtractor:
    def __init__(self, data):
        self.data = data

    def convert_to_meters(self, data):
        data = data.copy()

        transformer = Transformer.from_crs(
            "EPSG:4326",
            "EPSG:32633",
            always_xy=True
        )

        x, y = transformer.transform(
            data["Longitude"].to_numpy(),
            data["Latitude"].to_numpy()
        )

        data["X"] = x - x[0]
        data["Y"] = y - y[0]

        return data

    # Calculate turning radius using the parametric curvature method
    # the bigger the turning radius, the less sharp the turn is
    # for a straight line, the turning radius is infinite
    # (or a very large number because our data
    # never really shows a perfectly straight line)
    def calculate_turning_radius_parametric(self, data):
        # Parametric Curvature Method is used
        data = data.copy()

        # Calculate turning radius
        # Calculate the curvature using the parametric method
        # Curvature formula: k = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
        # where x' and y' are first derivatives,
        # and x'' and y'' are second derivatives

        dt = 0.04

        x = data["X"].to_numpy()
        y = data["Y"].to_numpy()

        # Smoothed coordinates
        data["X_smooth"] = savgol_filter(x, window, 3)
        data["Y_smooth"] = savgol_filter(y, window, 3)

        # Savitzky-Golay Filter (Best for preserving turn sharpness)
        # First derivatives
        dx = savgol_filter(x, window, 3, deriv=1, delta=dt)
        dy = savgol_filter(y, window, 3, deriv=1, delta=dt)

        # Second derivatives
        ddx = savgol_filter(x, window, 3, deriv=2, delta=dt)
        ddy = savgol_filter(y, window, 3, deriv=2, delta=dt)

        # Calculate curvature
        numerator = dx * ddy - dy * ddx
        denominator = (dx**2 + dy**2)**(3/2)

        # np.divide used to avoid division by zero 
        # (when e.g. vehicle is stationary)
        curvature = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan),
            where=denominator > 1e-12
        )

        e = 1e-6  # small value to avoid division by zero
        # Calculate turning radius
        turning_radius = 1 / np.maximum(np.abs(curvature), e)
        data["turning_radius_parametric"] = turning_radius
        data["signed_curvature_parametric"] = curvature
        data["turning_curvature_parametric"] = np.abs(curvature)

        return data

    # 3-Point Circle Method + moving average smoothing
    def calculate_turning_radius_3point(self, data, point_step=1, window=5):
        data = data.copy()

        x = data["X"].to_numpy()
        y = data["Y"].to_numpy()

        curvature = np.full(len(data), np.nan)

        for i in range(point_step, len(data) - point_step):

            x1, y1 = x[i - point_step], y[i - point_step]
            x2, y2 = x[i], y[i]
            x3, y3 = x[i + point_step], y[i + point_step]

            # Triangle side lengths
            a = np.hypot(x2 - x1, y2 - y1)
            b = np.hypot(x3 - x2, y3 - y2)
            c = np.hypot(x3 - x1, y3 - y1)

            # Cross product
            cross = (
                (x2 - x1) * (y3 - y1)
                - (y2 - y1) * (x3 - x1)
            )

            denominator = a * b * c

            if denominator > 1e-12:
                curvature[i] = 2 * cross / denominator

        # Raw signed curvature
        data["signed_curvature_raw"] = curvature

        # Smoothed signed curvature
        data["signed_curvature"] = (
            data["signed_curvature_raw"]
            .rolling(window=window, center=True, min_periods=1)
            .mean()
            .where(data["signed_curvature_raw"].notna())
        )

        data["turning_curvature"] = (data["signed_curvature"].abs())

        data["turning_radius"] = 1 / np.maximum(data["turning_curvature"], 1e-6)

        # Time differences
        data["Time"] = pd.to_datetime(data["Time"])
        dt = data["Time"].diff().dt.total_seconds()
        dt = dt.where(dt > 0)

        # Rate of curvature change
        data["turning_curvature_rate"] = (data["turning_curvature"].diff() / dt)

        # Rate of radius change
        data["turning_radius_rate"] = (data["turning_radius"].diff() / dt)

        return data

    def add_additional_features(self, data):
        data = data.copy()
        data["Time"] = pd.to_datetime(data["Time"])
        data["dt"] = data["Time"].diff().dt.total_seconds()
        data["dt"] = data["dt"].where(data["dt"] > 0)

        # Calculate speed rate
        data["speed_rate"] = data["Speed"].diff() / data["dt"]

        # Calculate distance traveled using the Euclidean distance formula
        # use it to calculate spatial curvature rate
        data["ds"] = np.hypot(
            data["X"].diff(),
            data["Y"].diff())

        data["distance"] = data["ds"].cumsum()

        data["spatial_curvature_rate"] = (
            data["turning_curvature"].diff()
            / data["ds"].where(data["ds"] > 1e-6)
        )

        # Calculate yaw rate and lateral acceleration curvatures
        # just an additional measure
        data["yaw_rate"] = np.deg2rad(data["GyroZ"])
        data["ax"] = data["GForceX"] * 9.81
        data["ay"] = data["GForceY"] * 9.81

        v = data["Speed"].where(data["Speed"] > 2.0)

        data["curvature_gyro"] = data["yaw_rate"] / v
        data["curvature_acc"] = data["ay"] / v**2

        return data

    def extract_values(self, data):
        data = self.convert_to_meters(data)
        data = self.calculate_turning_radius_parametric(data)
        data = self.calculate_turning_radius_3point(data)
        data = self.add_additional_features(data)
        return data
