import pandas as pd
import numpy as np
from pyproj import Transformer
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt


class DataExtractor:
    def __init__(self, data):
        self.data = data

    def prepare_data(self, data):
        data = data.copy()
        
        data["ax"] = data["GForceY"] * 9.81
        data["ay"] = data["GForceX"] * 9.81
        data["gx"] = data["GyroY"]
        data["gy"] = data["GyroX"]
        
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
    def calculate_turning_radius_parametric(self, data, window=11):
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

        data["distance"] = data["ds"].fillna(0).cumsum()

        data["spatial_curvature_rate"] = (
            data["turning_curvature"].diff()
            / data["ds"].where(data["ds"] > 1e-6)
        )

        # Calculate yaw rate and lateral acceleration curvatures
        # just an additional measure
        data["yaw_rate"] = np.deg2rad(data["GyroZ"])

        v = data["Speed"].where(data["Speed"] > 2.0)

        data["curvature_gyro_abs"] = data["yaw_rate_smooth"].abs() / v
        data["curvature_gyro_rate"] = savgol_filter(
            data["curvature_gyro_abs"].to_numpy(),
            window_length=11,
            polyorder=3,
            deriv=1,
            delta=0.04)

        data["curvature_acc"] = data["ay"] / v**2

        v = data["Speed"] / 3.6
        r = np.deg2rad(data["GyroZ"])
        ay = data["GForceX"] * 9.81

        v = v.where(v > 2.0)

        data["turning_radius_gyro"] = (
            v / r.abs().where(r.abs() > 0.01)
        )

        data["turning_radius_acc"] = (
            v**2 / ay.abs().where(ay.abs() > 0.1)
        )

        return data

    def plot_turning_radius_histogram(self, data, threshold=1.3):

        radius = data.loc[data["GForceX"].abs() > threshold, "turning_radius"]
        radius = radius[np.isfinite(radius)]
        radius = radius[radius > 0]

        plt.figure(figsize=(12, 6))

        plt.hist(
            radius,
            bins=np.arange(0, 102.5, 2.5),
            edgecolor="black"
        )

        plt.xlabel("Turning radius [m]")
        plt.ylabel("Number of samples")
        plt.title(f"Turning radius distribution 3-point |ay| > {threshold}")
        plt.grid(axis="y", alpha=0.3)

        plt.show()

    def plot_turning_radius_histogram_parametric(self, data, threshold=1.3):

        radius = data.loc[data["GForceX"].abs() > threshold,
                          "turning_radius_parametric"]

        radius = radius[np.isfinite(radius)]
        radius = radius[radius > 0]

        plt.figure(figsize=(12, 6))

        plt.hist(
            radius,
            bins=np.arange(0, 102.5, 2.5),
            edgecolor="black"
        )

        plt.xlabel("Turning radius [m]")
        plt.ylabel("Number of samples")
        plt.title(f"Turning radius distribution parametric |ay| > {threshold}")
        plt.grid(axis="y", alpha=0.3)

        plt.show()    

    def plot_radius_on_track(self, data):

        lap = data[data["Lap"] == 2]

        plt.figure(figsize=(14, 6))

        scatter = plt.scatter(
            lap["X"],
            lap["Y"],
            c=lap["turning_radius"],
            cmap="turbo",
            vmin=0,
            vmax=50,
            s=10
        )

        plt.colorbar(scatter, label="Turning radius [m]")

        plt.xlabel("X [m]")
        plt.ylabel("Y [m]")
        plt.title("Turning radius along trajectory")

        plt.axis("equal")
        plt.grid(alpha=0.3)
        plt.show()

    def compare_radius_histograms(self, data, threshold=1.3):

        bins = np.arange(0, 102.5, 2.5)

        plt.figure(figsize=(12, 6))
        
        radius_3 = data.loc[data["GForceX"].abs() > threshold, "turning_radius"]
        radius_parametric = data.loc[data["GForceX"].abs() > threshold, "turning_radius_parametric"]

        plt.hist(
            radius_3.dropna(),
            bins=bins,
            alpha=0.5,
            label="3-Point Circle"
        )

        plt.hist(
            radius_parametric.dropna(),
            bins=bins,
            alpha=0.5,
            label="Parametric"
        )

        plt.xlabel("Turning radius [m]")
        plt.ylabel("Number of samples")
        plt.title(f"Comparison of radius estimation methods |ay| > {threshold}")

        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()

    def plot_small_radius(self, data, radius_limit_lower=5, radius_limit_upper=10):

        lap = data[data["Lap"] == 2]

        small_radius = lap[
            (lap["turning_radius"] < radius_limit_upper) &
            (lap["turning_radius"] > radius_limit_lower)
        ]

        plt.figure(figsize=(14, 6))

        plt.plot(
            lap["X"],
            lap["Y"],
            color="gray",
            alpha=0.5,
            label="Trajectory"
        )

        plt.scatter(
            small_radius["X"],
            small_radius["Y"],
            color="red",
            s=15,
            label=f"{radius_limit_lower} m < Radius < {radius_limit_upper} m"
        )

        plt.xlabel("X [m]")
        plt.ylabel("Y [m]")
        plt.title("Small turning radius detection")

        plt.axis("equal")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()
    
    def calculate_dynamic_features(self, data, window=11):

        data = data.copy()

        # racebox sampling rate (25 Hz)
        dt = 0.04

        # yaw rate from deg/s to rad/s
        yaw_rate = np.deg2rad(data["GyroZ"].to_numpy())

        # Lateral acceleration in m/s²
        ay = data["GForceX"].to_numpy() * 9.81

        # Savitzky-Golay filter for smoothing yaw rate and lateral acceleration
        # same as in parametric curvature calculation,
        # but with a different window size
        data["yaw_rate_smooth"] = savgol_filter(yaw_rate, window, 3)

        data["ay_smooth"] = savgol_filter(ay, window, 3)

        # Yaw acceleration
        data["yaw_acceleration"] = savgol_filter(yaw_rate, window, 3, deriv=1, delta=dt)

        # Absolute yaw rate
        data["yaw_rate_abs"] = (data["yaw_rate_smooth"].abs())

        # Rate of absolute yaw rate
        data["yaw_rate_abs_rate"] = (
            np.sign(data["yaw_rate_smooth"]) * data["yaw_acceleration"])

        # Lateral jerk
        data["lateral_jerk"] = savgol_filter(ay, window, 3, deriv=1, delta=dt)

        # Rate of absolute lateral acceleration
        data["lateral_acc_abs_rate"] = (
            np.sign(data["ay_smooth"]) * data["lateral_jerk"])

        return data

    def plot_lateral_acceleration_histogram(self, data, threshold=1.3):

        ay = data["GForceX"].abs()

        # Selecting samples
        mask = ay > threshold

        ay_filtered = ay[mask].dropna()

        plt.figure(figsize=(14, 7))

        plt.hist(
            ay_filtered,
            bins=np.arange(1.3, 2.001, 0.025),
            edgecolor="black"
        )

        plt.xlabel("Lateral acceleration [g]")
        plt.ylabel("Number of samples")

        plt.xlim(1.25, 2.0)
        plt.xticks(np.arange(1.25, 2.01, 0.05))

        plt.title(
            f"Lateral acceleration distribution "
            f"(|ay| > {threshold} g)"
        )

        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()

    def extract_values(self, data):
        data = self.prepare_data(data)
        data = self.calculate_turning_radius_parametric(data)
        data = self.calculate_turning_radius_3point(data)
        data = self.calculate_dynamic_features(data)
        data = self.add_additional_features(data)
        # self.plot_lateral_acceleration_histogram(data)
        self.plot_turning_radius_histogram(data)
        self.plot_turning_radius_histogram_parametric(data)
        # self.plot_radius_on_track(data)
        self.compare_radius_histograms(data)
        # self.plot_small_radius(data)
        return data
