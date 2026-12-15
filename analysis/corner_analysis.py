import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from data_preparation.value_extraction import DataExtractor


def parameter_analysis(corner_data, corner_number):
    # plotting the paramters during the same turn
    # to establish the thresholds for each parameter

    corner_data = corner_data.copy()

    distance = (
        corner_data["distance"]
        - corner_data["distance"].iloc[0]
    )

    fig, axes = plt.subplots(
        8, 1,
        figsize=(15, 22),
        sharex=True
    )

    # 1. Speed
    axes[0].plot(
        distance,
        corner_data["Speed"]
    )
    axes[0].set_ylabel("Speed [km/h]")

    # 2. Longitudinal acceleration
    axes[1].plot(
        distance,
        corner_data["speed_rate"],
        label="Speed rate"
    )

    # axes[1].plot(
    #     distance,
    #     corner_data["ax"],
    #     label="IMU acceleration",
    #     alpha=0.7
    # )

    # axes[1].set_ylabel("Acc. [m/s²]")
    # axes[1].legend()

    # 3. Turning radius
    axes[2].plot(
        distance,
        corner_data["turning_radius"]
    )
    axes[2].set_ylabel("Radius [m]")
    axes[2].set_ylim(0, 100)

    # 4. Turning radius rate
    axes[3].plot(
        distance,
        corner_data["turning_radius_rate"]
    )
    axes[3].set_ylabel("Radius rate [m/s]")

    # Vidigal thresholds
    axes[3].axhline(20, color="red", linestyle="--")
    axes[3].axhline(-20, color="red", linestyle="--")

    # 5. Turning curvature
    # axes[2].plot(
    #     distance,
    #     corner_data["turning_curvature"]
    # )
    # axes[2].set_ylabel("Curvature [1/m]")

    # # 6. Turning curvature rate
    # axes[3].plot(
    #     distance,
    #     corner_data["turning_curvature_rate"]
    # )
    # axes[3].set_ylabel("Curv. rate [1/ms]")

    # 7. Spatial curvature rate
    # axes[6].plot(
    #     distance,
    #     corner_data["spatial_curvature_rate"]
    # )
    # axes[6].set_ylabel("Spatial rate [1/m²]")

    # 8. Absolute yaw rate
    # axes[4].plot(
    #     distance,
    #     corner_data["yaw_rate_abs"]
    # )
    # axes[4].set_ylabel("Yaw rate [rad/s]")
    axes[4].plot(
        distance,
        corner_data["yaw_rate_smooth"],
        label="Signed yaw rate"
    )

    axes[4].plot(
        distance,
        corner_data["yaw_rate_abs"],
        label="Absolute yaw rate",
        linestyle="--"
    )
    axes[4].legend()

    # 9. Rate of absolute yaw rate
    axes[5].plot(
        distance,
        corner_data["yaw_rate_abs_rate"]
    )
    axes[5].set_ylabel("Yaw abs rate [rad/s²]")
    
    axes[6].plot(
        distance,
        corner_data["curvature_gyro_abs"]
    )
    axes[6].set_ylabel("Curvature gyro abs")
    
    axes[7].plot(
        distance,
        corner_data["curvature_gyro_rate"]
    )
    axes[7].set_ylabel("Cur. gyro rate")

    # 10. Absolute lateral acceleration
    # axes[9].plot(
    #     distance,
    #     corner_data["ay_smooth"].abs()
    # )
    # axes[9].set_ylabel("Lat. acc. [m/s²]")

    # # 11. Rate of absolute lateral acceleration
    # axes[10].plot(
    #     distance,
    #     corner_data["lateral_acc_abs_rate"]
    # )
    # axes[10].set_ylabel("Lat. abs rate [m/s³]")

    # Common formatting
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.axhline(0, color="gray", alpha=0.5)

    axes[-1].set_xlabel("Distance [m]")

    fig.suptitle(f"Corner telemetry analysis - Corner {corner_number}")

    plt.tight_layout()
    plt.show()

def plot_selected_corner(lap, corner_data):

    fig, ax = plt.subplots(figsize=(15, 7))

    ax.plot(
        lap["X"],
        lap["Y"],
        color="gray",
        label="Full lap"
    )

    ax.plot(
        corner_data["X"],
        corner_data["Y"],
        color="red",
        linewidth=3,
        label="Selected corner"
    )

    ax.scatter(
        corner_data["X"].iloc[0],
        corner_data["Y"].iloc[0],
        color="green",
        s=70,
        label="Start",
        zorder=5
    )

    ax.scatter(
        corner_data["X"].iloc[-1],
        corner_data["Y"].iloc[-1],
        color="black",
        s=70,
        label="End",
        zorder=5
    )

    ax.set_aspect("equal")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("Selected corner on track")

    ax.legend()
    ax.grid(alpha=0.3)

    plt.show()


data = pd.read_csv("data/endurance_fsaa.csv")

lap = data[data["Lap"].isin([2, 3])].copy()
lap = lap.reset_index(drop=True)

extractor = DataExtractor(lap)
lap_fr = lap.iloc[250:370].copy()
lap = extractor.extract_values(lap)
# lap_fr = extractor.extract_values(lap_fr)

# corner parameters (for lap 2):
# corner 1: [250:370]
# corner 2: [500:580]
# corner 3: [550:640]
# corner 4: [620:700]
# corner 5: [680:810]
# corner 6: [960:1080]
# corner 7: [1060:1240]
# corner 8: [1350:1470]
# corner 9: [1420:1550]

corner_data_1 = lap.iloc[250:370].copy()
corner_data_2 = lap.iloc[500:580].copy()
corner_data_3 = lap.iloc[550:640].copy()
corner_data_4 = lap.iloc[620:710].copy()
corner_data_5 = lap.iloc[680:795].copy()
corner_data_6 = lap.iloc[960:1080].copy()
corner_data_7 = lap.iloc[1060:1240].copy()
corner_data_8 = lap.iloc[1350:1470].copy()
corner_data_9 = lap.iloc[1420:1550].copy()

straight_data_1 = lap.iloc[1:85].copy()
straight_data_2 = lap.iloc[200:250].copy()
straight_data_3 = lap.iloc[440:500].copy()
straight_data_4 = lap.iloc[795:830].copy()
straight_data_5 = lap.iloc[910:950].copy()
straight_data_6 = lap.iloc[1310:1350].copy()
plot_selected_corner(lap, corner_data_4)

corner_ranges = {
    1: (250, 390),
    2: (500, 580),
    3: (550, 640),
    4: (620, 710),
    5: (680, 810),
    6: (960, 1080),
    7: (1060, 1240),
    8: (1350, 1470),
    9: (1420, 1550)
}

straight_ranges = {
    1: (1, 85),
    2: (200, 250),
    3: (440, 500),
    4: (795, 830),
    5: (910, 950),
    6: (1310, 1350)
}

# i = 1
# for corner_id, (start, end) in corner_ranges.items():

#     corner_data = lap.iloc[start:end].copy()

#     print(f"Corner {corner_id}")

#     parameter_analysis(corner_data, i)
#     i += 1

# j = 1
# for corner_id, (start, end) in straight_ranges.items():

#     corner_data = lap.iloc[start:end].copy()

#     print(f"Straight {corner_id}")

#     parameter_analysis(corner_data, j)
#     j += 1


# statistics of each corner
def analyse_corner_parameters(lap, corner_ranges):

    parameters = [
        "yaw_rate_abs",
        "yaw_rate_abs_rate",
        "curvature_gyro_abs",
        "curvature_gyro_rate"
    ]

    results = []

    for corner_id, (start, end) in corner_ranges.items():

        corner = lap.iloc[start:end]

        for parameter in parameters:

            values = corner[parameter].replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            if values.empty:
                continue

            results.append({
                "corner": corner_id,
                "parameter": parameter,
                "min": values.min(),
                "max": values.max(),
                "mean": values.mean(),
                "median": values.median(),
                "std": values.std(),
                "p05": values.quantile(0.05),
                "p25": values.quantile(0.25),
                "p75": values.quantile(0.75),
                "p95": values.quantile(0.95),
                "p99": values.quantile(0.99)
            })

    return pd.DataFrame(results)


# statistics = analyse_corner_parameters(lap, corner_ranges)

# print(statistics.round(4))

# statistics.to_csv("results/corner_statistics.csv", index=False)

def estimate_straight_thresholds(
    lap,
    straight_ranges,
    percentile=0.99
):

    straight_data = pd.concat([
        lap.iloc[start:end]
        for start, end in straight_ranges.values()
    ])

    parameters = [
        "yaw_rate_abs",
        "yaw_rate_abs_rate",
        "curvature_gyro_abs",
        "curvature_gyro_rate"
    ]

    thresholds = {}

    for parameter in parameters:

        values = (
            straight_data[parameter]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .abs()
        )

        thresholds[parameter] = values.quantile(
            percentile
        )

    return thresholds


thresholds = estimate_straight_thresholds(lap, straight_ranges, percentile=0.99)

for parameter, threshold in thresholds.items():
    print(f"{parameter}: {threshold:.5f}")

results = []

for percentile in [0.50, 0.75, 0.90, 0.95, 0.98, 0.99]:

    thresholds = estimate_straight_thresholds(
        lap,
        straight_ranges,
        percentile=percentile
    )

    results.append({
        "percentile": percentile,
        **thresholds
    })

results = pd.DataFrame(results)

print(results.round(5).to_string(index=False))

yaw_thresholds = np.arange(0.10, 0.601, 0.025)

curvature_thresholds = np.arange(0.005, 0.041, 0.001)

def label_corner(corner_data, corner_id):

    distance = (
        corner_data["distance"]
        - corner_data["distance"].iloc[0]
    )

    fig, axes = plt.subplots(
        4, 1,
        figsize=(15, 10),
        sharex=True,
        layout="constrained"
    )

    axes[0].plot(
        distance,
        corner_data["Speed"]
    )
    axes[0].set_ylabel("Speed")

    axes[1].plot(
        distance,
        corner_data["ay_smooth"].abs()
    )
    axes[1].set_ylabel("Lateral acceleration")

    axes[2].plot(
        distance,
        corner_data["yaw_rate_abs"]
    )
    axes[2].set_ylabel("Yaw rate")

    axes[3].plot(
        distance,
        corner_data["curvature_gyro_abs"]
    )
    axes[3].set_ylabel("Gyro curvature")

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"Corner {corner_id}: Select A, B, C, D"
    )

    points = plt.ginput(4, timeout=0)

    plt.close(fig)

    if len(points) != 4:
        raise ValueError("Select exactly four points")

    boundaries = [point[0] for point in points]

    if boundaries != sorted(boundaries):
        raise ValueError("Select points in driving order")

    return boundaries

def assign_corner_phases(corner_data, boundaries):

    corner_data = corner_data.copy()

    distance = (
        corner_data["distance"]
        - corner_data["distance"].iloc[0]
    )

    A, B, C, D = boundaries

    corner_data["manual_state"] = np.select(
        [
            (distance >= A) & (distance < B),
            (distance >= B) & (distance < C),
            (distance >= C) & (distance <= D)
        ],
        [
            "corner_entry",
            "mid_corner",
            "corner_exit"
        ],
        default="unknown"
    )

    return corner_data

# corner_data = lap.iloc[1420:1560].copy()

# boundaries = label_corner(
#     corner_data,
#     corner_id=9
# )

# labelled_corner = assign_corner_phases(
#     corner_data,
#     boundaries
# )

# print(boundaries)

# print(
#     labelled_corner["manual_state"].value_counts()
# )

corner_boundaries = {
    1: (13.7, 30.1, 68.5, 78.1),
    2: (7.5, 12.5, 20.5, 28.4),
    3: (8.5, 14, 25, 32.5),
    4: (6.2, 12, 22.5, 35),
    5: (11.5, 22.4, 30.6, 52.7),
    6: (17.7, 24, 30, 47.5),
    7: (3.8, 24.1, 85, 113.2),
    8: (12.8, 21.4, 25, 34.5),
    9: (9, 15, 24.5, 51)
}

data = pd.read_csv("data/endurance_fsaa.csv")

lap = data[data["Lap"].isin([2, 3])].copy()

lap = lap.sort_values("Time").reset_index(drop=True)

extractor = DataExtractor(lap)
lap = extractor.extract_values(lap)


def label_all_corners(lap, corner_ranges, corner_boundaries):

    lap = lap.copy().reset_index(drop=True)

    lap["manual_state"] = "unknown"
    lap["corner_id"] = pd.Series(
        pd.NA,
        index=lap.index,
        dtype="Int64"
    )

    for corner_id, (start, end) in corner_ranges.items():

        corner_data = lap.iloc[start:end]

        distance = (
            corner_data["distance"]
            - corner_data["distance"].iloc[0]
        )

        A, B, C, D = corner_boundaries[corner_id]

        if not (
            distance.iloc[0] <= A < B < C < D
            <= distance.iloc[-1]
        ):
            raise ValueError(
                f"Invalid boundaries for corner {corner_id}"
            )

        phases = {
            "corner_entry": (
                (distance >= A) & (distance < B)
            ),

            "mid_corner": (
                (distance >= B) & (distance < C)
            ),

            "corner_exit": (
                (distance >= C) & (distance < D)
            )
        }

        for state, mask in phases.items():

            indices = corner_data.index[mask]

            # Checking for overlapping labels
            conflict = (
                lap.loc[indices, "manual_state"] != "unknown"
            )

            if conflict.any():

                conflict_indices = conflict.index[conflict]

                raise ValueError(
                    f"Overlapping labels in corner {corner_id}: "
                    f"{conflict_indices.tolist()}"
                )

            lap.loc[indices, "manual_state"] = state
            lap.loc[indices, "corner_id"] = corner_id

    return lap


labelled_data = label_all_corners(
    lap,
    corner_ranges,
    corner_boundaries
)

print(
    labelled_data["manual_state"].value_counts()
)
