# Edge Deployment Notes

## Raspberry Pi target

Use a 64-bit Raspberry Pi OS release supported by the selected LiteRT wheel. Replace `EquipmentSimulator` with an adapter for the chosen temperature, vibration, current, and RPM interfaces. Confirm units, sampling frequency, timestamp behavior, and sensor-failure handling before using the trained feature contract.

## NVIDIA Jetson target

Match the Python and framework environment to the installed JetPack release. NVIDIA publishes a JetPack-to-TensorFlow compatibility matrix. LiteRT CPU inference can run without claiming GPU acceleration; accelerated deployment requires a separate measured implementation.

## Required acceptance measurements

- End-to-end sample and inference latency
- CPU, memory, storage, temperature, and power consumption
- Behavior during broker and network outages
- Sensor disconnect and invalid-reading behavior
- Model accuracy and false-alert rate on representative machine data

Until these are recorded, Raspberry Pi and Jetson remain target platforms rather than tested deployments.
