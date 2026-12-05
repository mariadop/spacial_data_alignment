import pandas as pd
import numpy as np
from pyproj import Transformer
from scipy.signal import savgol_filter

# this class extracts the curvature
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
    # (or a very large number because our data never really shows a perferctly straight line)
    def calculate_turning_radius_parametric(self, data):
        # Parametric Curvature Method is used
        data = data.copy()
        
        # Savitzky-Golay Filter (Best for preserving turn sharpness)
        data["X_filtered"] = savgol_filter(data["X"], 5, 3)
        data["Y_filtered"] = savgol_filter(data["Y"], 5, 3)

        # Calculate turning radius
        # Calculate the curvature using the parametric method
        # Curvature formula: k = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
        # where x' and y' are first derivatives, and x'' and y'' are second derivatives
            
        # Calculate first derivatives
        dx = np.gradient(data["X_filtered"])
        dy = np.gradient(data["Y_filtered"])
            
        # Calculate second derivatives
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)
            
        # Calculate curvature
        numerator = dx * ddy - dy * ddx
        denominator = (dx**2 + dy**2)**(3/2)

        # np.divide used to avoid division by zero (when e.g. vehicle is stationary)
        curvature = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan),
            where=denominator > 1e-12
        )
            
        e = 1e-6  # small value to avoid division by zero
        # Calculate turning radius
        turning_radius = 1 / np.maximum(np.abs(curvature), e)
        data["turning_radius"] = turning_radius
        data["signed_curvature"] = curvature
        data["turning_curvature"] = np.abs(curvature)

        return data
    
    # 3-Point Circle Method + moving average smoothing
    def calculate_turning_radius_3point(self, data):
        data = data.copy()
        
        # Calculate turning radius using the 3-point circle method
        turning_radius = []
        for i in range(len(data)):
            if i < 1 or i > len(data) - 2:
                turning_radius.append(np.nan)
                continue
            
            x1, y1 = data.iloc[i - 1][["X", "Y"]]
            x2, y2 = data.iloc[i][["X", "Y"]]
            x3, y3 = data.iloc[i + 1][["X", "Y"]]
            
            # Calculate the lengths of the sides of the triangle
            a = np.hypot(x2 - x1, y2 - y1)
            b = np.hypot(x3 - x2, y3 - y2)
            c = np.hypot(x3 - x1, y3 - y1)
            
            # Calculate the area of the triangle using Heron's formula
            s = (a + b + c) / 2
            area = np.sqrt(s * (s - a) * (s - b) * (s - c))
            
            # Calculate the turning radius
            if area == 0:
                turning_radius.append(np.nan)
            else:
                radius = (a * b * c) / (4 * area)
                turning_radius.append(radius)
        
        data["turning_radius"] = turning_radius
        
        # Apply moving average smoothing to the turning radius
        data["turning_radius"] = data["turning_radius"].rolling(window=5, min_periods=1).mean()
        
        turning_radius_rate = []
        for i in range(len(data)):
            if data["turning_radius"].iloc[i] < 0:
                data["turning_radius"].iloc[i] = np.nan
            
            Ri = data["turning_radius"].iloc[i]
            Ri_next = data["turning_radius"].iloc[i + 1]
            time_diff = data["Time"].iloc[i + 1].to_datetime() - data["Time"].iloc[i].to_datetime()
            
            turning_radius_rate.append((Ri_next - Ri) / (time_diff.total_seconds()))
        
        return data