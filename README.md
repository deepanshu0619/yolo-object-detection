# YOLOv8 Object Detection with Tkinter GUI

This project implements a real-time object detection application using YOLOv8, OpenCV, and Tkinter. The application captures live video from a webcam, detects objects, and announces them using Text-to-Speech (TTS). Additionally, the user can interact with the detected objects through a GUI for correction and retraining purposes.

## Features

- **Real-time Object Detection**: Detects objects in live video using YOLOv8.
- **Text-to-Speech (TTS)**: Announces detected objects in real time.
- **GUI Interface**: Displays detected objects with confidence scores and allows user interaction for corrections.
- **Object Feedback**: Mark objects as correct or incorrect and retrain the model with corrections (placeholder for actual retraining).
- **Pause/Resume Detection**: Pause or resume the object detection process.
- **Reset Detected Objects**: Clear the list of spoken objects.

## Requirements

- **Python 3.x**
- `torch` (PyTorch)
- `opencv-python` (OpenCV)
- `pyttsx3` (Text-to-Speech)
- `ultralytics` (YOLOv8)
- `Pillow` (Image handling for Tkinter)

You can install the required dependencies with the following command:

```bash
pip install torch opencv-python pyttsx3 ultralytics Pillow
Setup Instructions
Clone the repository:

bash
Copy code
git clone https://github.com/yourusername/yolo-object-detection.git
Navigate to the project folder:

bash
Copy code
cd yolo-object-detection
Download the YOLOv8 model files:

Download the YOLOv8 model weights (e.g., yolov8n.pt) from the Ultralytics repository or train your own.

Place the model file in the project directory.

Run the object detection application:

bash
Copy code
python object_detector.py
This will launch the Tkinter GUI and start the webcam feed with object detection.

GUI Features
Detected Objects: The detected objects will be listed in the GUI along with their confidence scores.

Correction Options: Users can mark objects as correct or incorrect and enter corrections.

Retrain Model (Placeholder): The retraining button allows you to simulate retraining the model with corrected object labels. Actual retraining logic can be implemented.

Pause/Resume Detection: Pause the object detection if needed.

Stop Detection: Stop the application.

Object Detection Workflow
The webcam feed is captured using OpenCV.

YOLOv8 processes the frames in real-time and detects objects.

Detected objects are drawn with bounding boxes and their labels.

Text-to-Speech announces the detected object name.

The user can interact with the displayed objects in the GUI to correct object names.

Retraining the Model (Placeholder)
Currently, the model retraining feature is a placeholder. The Retrain Model button allows users to correct object labels. Once corrections are made, you can add logic to retrain the model with the corrected labels.

Troubleshooting
1. Webcam Not Detected
Ensure your webcam is correctly connected and accessible by OpenCV.

Check if other applications are using the webcam and close them.

2. Model Not Found
Ensure you have the correct YOLOv8 model weights (e.g., yolov8n.pt) in the project directory.

3. TTS Issues
If the TTS engine (pyttsx3) is not working, ensure you have the required dependencies installed.

Future Enhancements
Implement actual model retraining logic with corrected labels.

Improve the object correction UI with more detailed options.

Optimize the object detection for better performance.
