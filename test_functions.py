from data_preparation.value_extraction import DataExtractor
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# def enable_data(fig, ax, data):
#     points = []

#     def onclick(event):
#         if event.inaxes != ax:
#             return

#         # Pomijanie kliknięć podczas zoomowania
#         if fig.canvas.toolbar and fig.canvas.toolbar.mode:
#             return

#         if event.button != 1:
#             return

#         points.append((event.xdata, event.ydata))

#         ax.scatter(
#             event.xdata, event.ydata,
#             color="black", s=20, zorder=10
#         )
#         x, y = event.xdata, event.ydata
        
#         distances = np.hypot(data["X"] - x, data["Y"] - y)

#         idx = distances.idxmin()
#         point = data.loc[idx]

#         ax_value = point["GForceY"] * 9.81
#         ay_value = point["GForceX"] * 9.81
#         yaw_rate = point["GyroZ"]
#         turning_radius = point["turning_radius"]

#         ax.annotate(
#             f"Lap: {int(point['Lap'])}\n"
#             f"ax: {ax_value:.2f} m/s²\n"
#             f"ay: {ay_value:.2f} m/s²\n"
#             f"Yaw rate: {yaw_rate:.2f} °/s\n"
#             f"Turning radius: {turning_radius:.2f} m",
#             xy=(point["X"], point["Y"]),
#             xytext=(10, 10),
#             textcoords="offset points",
#             bbox=dict(facecolor="white", alpha=0.8),
#             zorder=11
#         )

#         fig.canvas.draw_idle()

#     fig.canvas.mpl_connect("button_press_event", onclick)

# data = pd.read_csv("data/endurance_fsaa.csv")
# data = data[(data["Lap"] != 1) & (data["Lap"] != 0)]

# data_extractor = DataExtractor(data)

# data_clean = data_extractor.prepare_data(data)
# data_clean = data_extractor.calculate_turning_radius_parametric(data_clean)

# data_clean.to_csv("data/fsaa_with_turning_radius.csv", index=False)

# plt.figure(figsize=(12, 8))

# for lap_id, lap in data_clean.groupby("Lap"):
#     plt.plot(
#         lap["X"],
#         lap["Y"],
#         label=f"Lap {lap_id}"
#     )

# plt.xlabel("Longitude")
# plt.ylabel("Latitude")
# plt.title("Comparison of lap trajectories FSAA")
# plt.grid()
# plt.axis("equal")
# plt.legend()

# enable_data(plt.gcf(), plt.gca(), data_clean)

# plt.show()
data = pd.read_csv("data/endurance_fsaa.csv")
data = data[(data["Lap"] != 1) & (data["Lap"] != 0)]
extractor = DataExtractor(data)
data = extractor.extract_values(data)

valid = data[
    np.isfinite(data["turning_radius"])
    & (data["turning_radius"] > 0)
].copy()

valid["small_radius"] = valid["turning_radius"] < 5

statistics = valid.groupby("Lap").agg(
    total_samples=("turning_radius", "count"),
    small_radius_samples=("small_radius", "sum"),
    small_radius_percentage=("small_radius", "mean")
)

statistics["small_radius_percentage"] *= 100

print(statistics)
