This project is meant to analyse and create an algorithm that will allow spacial alignment of data from several laps driven on the same circuit
with unknown circuit geometry (width, length, GPS location).
Spacial alignment will allow comparison of the data regardless of the raceline the driver chosen during the lap.

Available data (used in analysis and algorithm creation):
  Racebox Micro sensor:
  - GPS -> latitude, longitude, altitude
  - Accelerometer -> Ax, Ay, Az
  - Gyroscope -> GyroX, GyroY, GyroZ
  - Speed (m/s)
  - GForce -> GForceX, GForceY, GForceZ
  - TimeStamp
  - Lap (number of the lap, divided by the RaceBox software)
