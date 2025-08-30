from PIL import Image, ImageTk
import cv2
import pyttsx3
import torch
import tkinter as tk
from tkinter import messagebox
from ultralytics import YOLO
from threading import Thread
import time

# Initialize TTS
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# Load YOLO model and check device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"[INFO] Using device: {device.upper()}")
model = YOLO("yolov8n.pt").to(device)

# GUI setup
root = tk.Tk()
root.title("Object Detection")

canvas = tk.Canvas(root, width=640, height=480)
canvas.pack()

object_frame = tk.Frame(root)
object_frame.pack()

fps_label = tk.Label(root, text="FPS: 0")
fps_label.pack()

train_button = tk.Button(root, text="Retrain Model")
train_button.pack()

reset_button = tk.Button(root, text="Reset Spoken Objects")
reset_button.pack()

pause_button = tk.Button(root, text="Pause Detection", bg="orange")
pause_button.pack()

stop_button = tk.Button(root, text="Stop Detection", fg="white", bg="red", command=root.destroy)
stop_button.pack()

# Variables
spoken_objects = set()
object_names = []
checkboxes = []
detections_correct = {}
last_detected_objects = []
ignored_objects = set()
object_check_times = {}
corrections = {}
pause_detection = False

# Threaded speech
def speak(text):
    def do_speak():
        try:
            engine.say(text)
            engine.runAndWait()
        except RuntimeError:
            pass  # avoid error if run loop already active
    Thread(target=do_speak, daemon=True).start()

# Toggle pause
def toggle_pause():
    global pause_detection
    pause_detection = not pause_detection
    pause_button.config(text="Resume Detection" if pause_detection else "Pause Detection")

pause_button.config(command=toggle_pause)

# Update object display
def update_object_names(detected_objects):
    global last_detected_objects, pause_detection

    new_names = sorted([obj for obj, _ in detected_objects])
    old_names = sorted([obj for obj, _ in last_detected_objects])
    if new_names == old_names:
        return

    last_detected_objects = detected_objects.copy()

    for widget in object_frame.winfo_children():
        widget.destroy()

    object_names.clear()
    checkboxes.clear()
    detections_correct.clear()

    for idx, (obj, conf) in enumerate(detected_objects):
        display_name = corrections.get(obj, obj)

        tk.Label(object_frame, text=f"{display_name} ({conf:.2f})").grid(row=idx, column=0, sticky="w")

        name_var = tk.StringVar(value=display_name)
        entry = tk.Entry(object_frame, textvariable=name_var, width=15)
        entry.grid(row=idx, column=1)

        correct_var = tk.BooleanVar(value=False)
        wrong_var = tk.BooleanVar(value=False)

        correct_check = tk.Checkbutton(object_frame, text="Correct", variable=correct_var)
        correct_check.grid(row=idx, column=2)

        wrong_check = tk.Checkbutton(object_frame, text="Wrong", variable=wrong_var)
        wrong_check.grid(row=idx, column=3)

        def on_wrong_checked(obj=obj, var=wrong_var, name_var=name_var):
            global pause_detection
            if var.get():
                pause_detection = True
                messagebox.showinfo("Correction", f"Paused. Please rename '{obj}' if incorrect.")
                corrected_name = name_var.get()
                corrections[obj] = corrected_name
                spoken_objects.discard(obj)  # allow re-speaking
                pause_detection = False

        wrong_var.trace_add('write', lambda *args, obj=obj, var=wrong_var, name_var=name_var: on_wrong_checked(obj, var, name_var))

        checkboxes.append((correct_var, wrong_var, name_var))
        object_names.append(obj)
        detections_correct[obj] = False

# Retraining logic (placeholder)
def retrain_model():
    corrected_detections = []
    for idx, (correct_var, _, name_var) in enumerate(checkboxes):
        name = name_var.get()
        if correct_var.get():
            detections_correct[name] = True
            object_check_times[name] = time.time()
        else:
            corrected_detections.append(name)

    if corrected_detections:
        messagebox.showinfo("Retraining", f"Retraining with: {', '.join(corrected_detections)}")
        # Add your retraining logic here
        messagebox.showinfo("Retraining", "Retraining complete.")
    else:
        messagebox.showinfo("Retraining", "All detections are correct.")

train_button.config(command=retrain_model)
reset_button.config(command=lambda: spoken_objects.clear())

# Main detection loop
def start_detection():
    global pause_detection
    cap = cv2.VideoCapture(0)
    frame_count = 0
    start_time = cv2.getTickCount()

    while cap.isOpened() and root.winfo_exists():
        if pause_detection:
            time.sleep(0.1)
            continue

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_count += 1
        if frame_count % 2 != 0:
            continue

        results = model.predict(source=frame, imgsz=320, conf=0.3, device=device, verbose=False)
        detected_objects = []

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                name = model.names[cls_id]
                name = corrections.get(name, name)
                conf = box.conf[0].item()
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                if name in ignored_objects:
                    continue

                if name in object_check_times and (time.time() - object_check_times[name]) >= 30:
                    ignored_objects.add(name)
                    continue

                if name not in spoken_objects:
                    speak(f"I see a {name}")
                    spoken_objects.add(name)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{name} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                detected_objects.append((name, conf))

        update_object_names(detected_objects)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img_tk = ImageTk.PhotoImage(image=img)
        canvas.create_image(0, 0, image=img_tk, anchor=tk.NW)
        canvas.image = img_tk

        time_elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
        fps = frame_count / time_elapsed
        fps_label.config(text=f"FPS: {fps:.2f}")
        root.update_idletasks()
        root.update()

    cap.release()
    cv2.destroyAllWindows()

# Start detection in thread
Thread(target=start_detection, daemon=True).start()
root.mainloop()