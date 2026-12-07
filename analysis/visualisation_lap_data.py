import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pyproj import Transformer
from matplotlib.ticker import MultipleLocator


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

    return data

def enable_distance_measurement_and_data(fig, ax, data):
    points = []

    def onclick(event):
        if event.inaxes != ax:
            return

        # Pomijanie kliknięć podczas zoomowania
        if fig.canvas.toolbar and fig.canvas.toolbar.mode:
            return

        if event.button != 1:
            return

        points.append((event.xdata, event.ydata))

        ax.scatter(
            event.xdata, event.ydata,
            color="black", s=20, zorder=10
        )
        x, y = event.xdata, event.ydata
        
        distances = np.hypot(data["X"] - x, data["Y"] - y)

        idx = distances.idxmin()
        point = data.loc[idx]

        ax_value = point["GForceX"] * 9.81
        ay_value = point["GForceY"] * 9.81
        yaw_rate = point["GyroZ"]

        ax.annotate(
            f"Lap: {int(point['Lap'])}\n"
            f"ax: {ax_value:.2f} m/s²\n"
            f"ay: {ay_value:.2f} m/s²\n"
            f"Yaw rate: {yaw_rate:.2f} °/s\n"
            xy=(point["X"], point["Y"]),
            xytext=(10, 10),
            textcoords="offset points",
            bbox=dict(facecolor="white", alpha=0.8),
            zorder=11
        )
        
        if len(points) == 2:
            x1, y1 = points[0]
            x2, y2 = points[1]

            distance = np.hypot(x2 - x1, y2 - y1)

            ax.plot(
                [x1, x2], [y1, y2],
                color="black", linestyle="--"
            )

            ax.annotate(
                f"{distance:.2f} m",
                xy=((x1 + x2) / 2, (y1 + y2) / 2),
                xytext=(10, 10),
                textcoords="offset points",
                bbox=dict(facecolor="white", alpha=0.8)
            )

            print(f"Distance: {distance:.2f} m")

            points.clear()

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", onclick)

endurance_fsaa = pd.read_csv("data/endurance_fsaa.csv")
endurance_fsaa = endurance_fsaa.dropna()
endurance_clean_fsaa = endurance_fsaa[(endurance_fsaa["Lap"] != 1) & (endurance_fsaa["Lap"] != 0)]

endurance_fsp = pd.read_csv("data/endurance_fsp.csv")
endurance_fsp = endurance_fsp.dropna()
endurance_clean_fsp = endurance_fsp[(endurance_fsp["Lap"] != 0) & (endurance_fsp["Lap"] != 21)
                                    & (endurance_fsp["Lap"] != 10)]

endurance_clean_fsaa = convert_to_meters(endurance_clean_fsaa)
endurance_clean_fsp = convert_to_meters(endurance_clean_fsp)



endurance_clean_fsaa.to_csv("data/endurance_clean_fsaa.csv", index=False)

print(max(endurance_clean_fsaa["Speed"])/4)
print(max(endurance_clean_fsp["Speed"])/4)

# FSAA
plt.figure(figsize=(12, 8))

for lap_id, lap in endurance_clean_fsaa.groupby("Lap"):
    plt.plot(
        lap["X"],
        lap["Y"],
        label=f"Lap {lap_id}"
    )

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Comparison of lap trajectories FSAA")
plt.grid()
plt.axis("equal")
plt.legend()

enable_distance_measurement_and_data(plt.gcf(), plt.gca(), endurance_clean_fsaa)

# FSP
plt.figure(figsize=(12, 8))

for lap_id, lap in endurance_clean_fsp.groupby("Lap"):
    plt.plot(
        lap["X"],
        lap["Y"],
        label=f"Lap {lap_id}"
    )

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Comparison of lap trajectories FSP")
plt.grid()
plt.axis("equal")
plt.legend()

enable_distance_measurement_and_data(plt.gcf(), plt.gca(), endurance_clean_fsp)

plt.show()
