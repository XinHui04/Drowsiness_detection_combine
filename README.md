# Drowsiness_detection

A comprehensive driver drowsiness detection system using deep learning models (YOLO, LSTM, CNN) and a user-friendly PyQt5 GUI. Supports detection using webcam, video, or photo input.

---

## Features

- Real-time drowsiness detection via webcam, video, or static photo
- Three selectable models: YOLO, LSTM, CNN
- Graphical interface for ease of use (PyQt5)
- Visual and probability feedback for eye and mouth states
- Support for GPU acceleration (ONNX, TensorFlow, PyTorch)

---

## Installation

### 1. 
#### Option 1: Clone the Repository

```sh
git clone https://github.com/XinHui04/Drowsiness_detection_combine.git
cd Drowsiness_detection_combine
```
#### Option 2:
Install the zip and unzip it

### 2. Install Python (if not already installed)

This project requires **Python 3.8+**.

### 3. Install Dependencies

The following command will install all required packages listed in your environment:
use the `requirements.txt` and install via:

```sh
pip install -r requirements.txt
```

*Tip: For GPU acceleration, ensure you have a compatible GPU and CUDA drivers installed. `onnxruntime-gpu` and `torch` are included for CUDA support.*

---

## Model Files

- Place your model files in the following paths:
    - YOLO: `YOLO/YOLO_Drowsiness_Detection.onnx`
    - LSTM: `LSTM/models/model.h5`
    - CNN: `CNN/drowsiness_cnn_model.keras`
- **Download/pretrain these models separately if not present.**

---

## How to Use

### 1. Run the Application

```sh
python UI.py
```
or, for alternative interfaces:
```sh
python drowsiness_detector_gui2.py
```
or
```sh
python drowsiness_detector_cnn.py
```

### 2. Using the GUI

- **Select Model:** Choose from YOLO, LSTM, or CNN.
- **Select Input:** Webcam, Video, or Photo.
- **Choose File:** (If using Video or Photo) Click to select your file.
- **Start Detection:** Click the button to begin. Real-time results will appear with status and probability feedback.

### 3. Stopping

- Close the OpenCV or application window to stop detection.

---

## Troubleshooting

- **Model not found:** Ensure your model files are in the correct directories.
- **ONNX/Tensorflow errors:** Check your CUDA/cuDNN installation and GPU compatibility.
- **PyQt5 errors:** Ensure you have all GUI dependencies installed.
- **Camera not working:** Make sure your webcam is connected and not used by another app.

---

## Development

- Code is organized by model (YOLO, LSTM, CNN) and UI.
- Contributions and PRs are welcome!

---

## Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [TensorFlow](https://www.tensorflow.org/)
- [ONNX Runtime](https://onnxruntime.ai/)
- [Mediapipe](https://mediapipe.dev/)
- [PyQt5](https://riverbankcomputing.com/software/pyqt/)
