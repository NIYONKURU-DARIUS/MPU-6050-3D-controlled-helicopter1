# ✈️ Real-Time 3D Aircraft Visualizer with MPU6050 and Python

This project visualizes real-time **pitch**, **roll**, and **yaw** angles from an **MPU6050 IMU sensor** using **Python (Matplotlib)** and an **Arduino**. It includes a **3D animated aircraft model** and live plots that update dynamically as the sensor moves.

---

## 📸 Preview

![3D Visualization Demo](preview.png)

*(Tip: Add a screenshot named `preview.png` after you run the visualization.)*

---

## ✨ Features

- 📡 Real-time serial data reading from Arduino  
- 📈 Live plotting of **pitch**, **roll**, and **yaw**  
- ✈️ Animated 3D aircraft visualization  
- 🔄 Yaw angle integration for realistic rotation  
- 🧠 Complementary filter for stable angle estimation  
- 🛠️ Clean and well-structured code

---

## 🧰 Hardware Requirements

- **MPU6050** IMU sensor  
- **Arduino UNO / Nano / Mega**  
- USB cable  
- PC with **Python 3.x**

---

## 📦 Software Requirements

- Arduino IDE  
- Python 3.x  
- Python libraries:
  ```bash
  pip install pyserial matplotlib numpy
