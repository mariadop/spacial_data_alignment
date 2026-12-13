import pandas as pd
from pyproj import Transformer
import numpy as np
import matplotlib.pyplot as plt

def convert_to_meters(data):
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
    data["ax"] = data["GForceY"] * 9.81
    data["ay"] = data["GForceX"] * 9.81
    data["gx"] = data["GyroY"]
    data["gy"] = data["GyroX"]

    return data

def group_by_laps(data):
    grouped = data.groupby("Lap")
    return [group for _, group in grouped]

endurance_fsaa = pd.read_csv("data/endurance_fsaa.csv")

endurance_fsaa = endurance_fsaa[(endurance_fsaa["Lap"] > 1)]

endurance_fsaa = convert_to_meters(endurance_fsaa)
endurance_fsaa["Time"] = pd.to_datetime(endurance_fsaa["Time"])

data_grouped_fsaa = endurance_fsaa.groupby("Lap")

analysis_results = []

for lap_id, lap_data in data_grouped_fsaa:
    print(f"Lap: {lap_id}")
    print(f"Samples: {len(lap_data)}")

endurance_fsaa["dt"] = endurance_fsaa.groupby("Lap")["Time"].diff().dt.total_seconds()

endurance_fsaa["dx"] = endurance_fsaa.groupby("Lap")["X"].diff()
endurance_fsaa["dy"] = endurance_fsaa.groupby("Lap")["Y"].diff()

endurance_fsaa["distance_gps"] = np.hypot(endurance_fsaa["dx"], endurance_fsaa["dy"])

endurance_fsaa["prev_speed"] = endurance_fsaa.groupby("Lap")["Speed"].shift(1)

endurance_fsaa["distance_speed"] = (
    (endurance_fsaa["Speed"] + endurance_fsaa["prev_speed"]) / 2) * endurance_fsaa["dt"]

lap_summary = endurance_fsaa.groupby("Lap").agg(
    samples=("Record", "count"),
    duration=("dt", "sum"),
    length_gps=("distance_gps", "sum"),
    length_speed=("distance_speed", "sum"),
    mean_speed=("Speed", "mean"),
    max_speed=("Speed", "max")
)

endurance_fsaa["lap_time"] = endurance_fsaa.groupby("Lap")["dt"].cumsum().fillna(0)

endurance_fsaa["s_gps"] = endurance_fsaa.groupby("Lap")["distance_gps"].cumsum().fillna(0)

endurance_fsaa["s_speed"] = endurance_fsaa.groupby("Lap")["distance_speed"].cumsum().fillna(0)

# print(lap_summary.round(2))
# print(lap_summary.describe())

plt.figure(figsize=(12, 8))

for lap_id, lap in endurance_fsaa.groupby("Lap"):
    plt.plot(
        lap["lap_time"],
        lap["Speed"],
        label=f"Lap {lap_id}"
    )

plt.xlabel("Time")
plt.ylabel("Speed (m/s)")
plt.title("Comparison of speed over time FSAA")
plt.grid()
plt.legend()

plt.figure(figsize=(12, 8))

for lap_id, lap in endurance_fsaa.groupby("Lap"):
    plt.plot(
        lap["s_speed"],
        lap["Speed"],
        label=f"Lap {lap_id}"
    )

plt.xlabel("Distance Speed (meters)")
plt.ylabel("Speed (m/s)")
plt.title("Comparison of speed over distance (speed) FSAA")
plt.grid()
plt.legend()

plt.figure(figsize=(12, 8))
for lap_id, lap in endurance_fsaa.groupby("Lap"):
    plt.plot(
        lap["s_gps"],
        lap["Speed"],
        label=f"Lap {lap_id}"
    )

plt.xlabel("Distance GPS (meters)")
plt.ylabel("Speed (m/s)")
plt.title("Comparison of speed over distance (gps) FSAA")
plt.grid()
plt.legend()

plt.figure(figsize=(12, 8))

for lap_id, lap in endurance_fsaa.groupby("Lap"):
    plt.plot(
        lap["lap_time"],
        lap["s_gps"],
        label=f"Lap {lap_id}"
    )

plt.xlabel("Time")
plt.ylabel("Distance GPS (cumulative meters)")
plt.title("Comparison of lap cumulative distances from GPS FSAA")
plt.grid()
plt.legend()

plt.figure(figsize=(12, 8))

for lap_id, lap in endurance_fsaa.groupby("Lap"):
    plt.plot(
        lap["lap_time"],
        lap["s_speed"],
        label=f"Lap {lap_id}"
    )

plt.xlabel("Time")
plt.ylabel("Distance Speed (cumulative meters)")
plt.title("Comparison of lap cumulative distances from Speed FSAA")
plt.grid()
plt.legend()

distances = [100, 200, 300, 400, 500, 600, 700, 800]

plt.figure(figsize=(12, 8))

for lap_id, lap in endurance_fsaa.groupby("Lap"):

    line, = plt.plot(
        lap["X"],
        lap["Y"],
        label=f"Lap {lap_id}",
        alpha=0.6
    )

    for distance in distances:

        if distance > lap["s_gps"].max():
            continue

        idx = (lap["s_gps"] - distance).abs().idxmin()
        point = lap.loc[idx]

        plt.scatter(
            point["X"],
            point["Y"],
            color=line.get_color(),
            s=30
        )

        plt.text(
            point["X"],
            point["Y"],
            f"{distance} m",
            fontsize=8
        )

plt.xlabel("X [m]")
plt.ylabel("Y [m]")
plt.title("Vehicle positions at equal cumulative distances")
plt.axis("equal")
plt.grid()
plt.legend()

plt.figure(figsize=(12, 8))

for lap_id, lap in endurance_fsaa.groupby("Lap"):
    plt.plot(
        lap["lap_time"],
        lap["GyroZ"],
        label=f"Lap {lap_id}"
    )

plt.xlabel("Time")
plt.ylabel("Yaw rate (°/s)")
plt.title("Comparison of yaw rate over time FSAA")
plt.grid()
plt.legend()

plt.show()
