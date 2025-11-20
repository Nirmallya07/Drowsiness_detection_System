# drowsiness_app_safe_stop.py
# Complete script — copy/paste and run.

# --- 1. IMPORT LIBRARIES ---
import threading
import time
import os
import gc
from scipy.spatial import distance as dist
from collections import OrderedDict
import numpy as np
import cv2
import dlib
from playsound3 import playsound
import customtkinter as ctk
from PIL import Image  # NOTE: don't import ImageTk when using CTkImage

# --- 2. CONFIGURATION & CONSTANTS ---
EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 20

# Define the indexes for the left and right eye landmarks (dlib 68-point model)
(lStart, lEnd) = (42, 48)
(rStart, rEnd) = (36, 42)

# Global variables for state management
global COUNTER, ALARM_ON, IS_RUNNING, EAR_VALUE
COUNTER = 0
ALARM_ON = False
IS_RUNNING = False
EAR_VALUE = 0.0

# Paths (Ensure 'shape_predictor_68_face_landmarks.dat' and 'alarm.wav' are in the same directory)
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"
ALARM_SOUND_PATH = "alarm.wav"

# --- 3. HELPER FUNCTIONS ---

def eye_aspect_ratio(eye):
    """Computes the Eye Aspect Ratio (EAR) based on vertical and horizontal distances."""
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear

# --- 4. Drowsiness Detector Class (Runs in a separate thread) ---

class VideoProcessor(threading.Thread):
    def __init__(self, detector, predictor, video_widget, status_label, ear_label, display_size=(600, 400)):
        super().__init__()
        self.detector = detector
        self.predictor = predictor
        self.video_widget = video_widget
        self.status_label = status_label
        self.ear_label = ear_label
        self.stop_event = threading.Event()
        self.cap = None
        self.display_size = display_size  # (width, height)
        self.daemon = True  # allow program to exit if only this thread remains

    def run(self):
        global COUNTER, ALARM_ON, IS_RUNNING, EAR_VALUE

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Error: Could not open camera.")
            self.stop_event.set()
            try:
                self.video_widget.after(0, lambda: self.video_widget.configure(text="ERROR: Camera not available.", text_color="red"))
            except Exception:
                pass
            return

        IS_RUNNING = True
        print("Video stream started in thread.")

        while not self.stop_event.is_set():
            # attempt to read a frame; if cap is released this should fail/return False
            try:
                ret, frame = self.cap.read()
            except Exception:
                ret = False
                frame = None

            if not ret or frame is None:
                # no frame obtained; break the loop so thread can finish
                break

            # --- CV PROCESSING ---
            frame = cv2.resize(frame, self.display_size)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = self.detector(gray, 0)

            EAR_VALUE = 0.0

            for rect in rects:
                shape = self.predictor(gray, rect)
                shape = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])

                leftEye = shape[lStart:lEnd]
                rightEye = shape[rStart:rEnd]

                leftEAR = eye_aspect_ratio(leftEye)
                rightEAR = eye_aspect_ratio(rightEye)

                EAR_VALUE = (leftEAR + rightEAR) / 2.0

                # --- DROWSINESS LOGIC ---
                if EAR_VALUE < EYE_AR_THRESH:
                    COUNTER += 1
                    cv2.putText(frame, "EYES CLOSED", (10, self.display_size[1] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                    if COUNTER >= EYE_AR_CONSEC_FRAMES:
                        if not ALARM_ON:
                            ALARM_ON = True
                            # play alarm in a daemon thread so it won't block shutdown
                            threading.Thread(target=playsound, args=(ALARM_SOUND_PATH,), daemon=True).start()

                        cv2.putText(frame, "!!! DROWSINESS ALERT !!!", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    COUNTER = 0
                    ALARM_ON = False

                # Draw the eyes
                leftEyeHull = cv2.convexHull(leftEye)
                rightEyeHull = cv2.convexHull(rightEye)
                cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

            # --- GUI UPDATES ---
            try:
                # update EAR label and status label on main thread
                self.ear_label.after(0, lambda v=EAR_VALUE: self.ear_label.configure(text=f"EAR: {v:.3f}"))
                if ALARM_ON:
                    self.status_label.after(0, lambda: self.status_label.configure(text="STATUS: DROWSY", text_color="red"))
                elif EAR_VALUE > 0.0:
                    self.status_label.after(0, lambda: self.status_label.configure(text="STATUS: ALERT", text_color="green"))
                else:
                    self.status_label.after(0, lambda: self.status_label.configure(text="STATUS: Searching...", text_color="yellow"))
            except Exception:
                pass

            # Convert to PIL Image and then to CTkImage (CTkImage handles HighDPI correctly)
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_image)
            try:
                ctk_img = ctk.CTkImage(light_image=pil_img, size=self.display_size)
            except Exception:
                ctk_img = None

            # Assign image to video widget on main thread
            def _set_image(img=ctk_img):
                try:
                    if img is not None:
                        self.video_widget.configure(image=img)
                        # keep a python reference so CTk doesn't garbage collect it immediately
                        self.video_widget.image = img
                    else:
                        self.video_widget.configure(text="Image conversion failed.")
                except Exception:
                    pass

            try:
                self.video_widget.after(0, _set_image)
            except Exception:
                pass

            # small sleep to limit CPU usage / match display fps
            time.sleep(1/30)

        # Cleanup when stopping
        try:
            if self.cap is not None:
                # release camera (may already be released in stop())
                try:
                    if hasattr(self.cap, "isOpened") and self.cap.isOpened():
                        self.cap.release()
                except Exception:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                self.cap = None
        except Exception:
            pass

        # Ensure any image in the widget is cleared (run on main thread)
        def _clear_widget_image():
            try:
                self.video_widget.configure(image=None)
            except Exception:
                pass
            if hasattr(self.video_widget, "image"):
                try:
                    self.video_widget.image = None
                except Exception:
                    self.video_widget.image = None
            try:
                gc.collect()
            except Exception:
                pass

        try:
            self.video_widget.after(0, _clear_widget_image)
        except Exception:
            pass

        IS_RUNNING = False
        print("Video stream stopped.")

    def stop(self):
        """
        Request the worker to stop and release the camera to unblock cap.read().
        This helps ensure the thread exits quickly so the main thread isn't left waiting.
        """
        self.stop_event.set()
        try:
            if self.cap is not None:
                try:
                    if hasattr(self.cap, "isOpened") and self.cap.isOpened():
                        self.cap.release()
                except Exception:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
        except Exception:
            pass

# --- 5. CustomTkinter APP Class ---

class DrowsinessApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # --- Configure main window ---
        self.title("AI Drowsiness Detection System")
        self.geometry("800x500")
        ctk.set_appearance_mode("Dark")

        # Initialize Dlib components
        try:
            self.detector = dlib.get_frontal_face_detector()
            self.predictor = dlib.shape_predictor(PREDICTOR_PATH)
            print("Dlib models loaded successfully.")
        except Exception as e:
            print(f"Error loading Dlib models: {e}")
            self.detector = None
            self.predictor = None

        self.video_thread = None

        # --- Setup Layout (Grid) ---
        self.grid_columnconfigure((0, 1), weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- Video Frame (Column 0) ---
        self.video_frame = ctk.CTkFrame(self, fg_color="black")
        self.video_frame.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")
        self.video_frame.grid_rowconfigure(0, weight=1)
        self.video_frame.grid_columnconfigure(0, weight=1)

        # Placeholder for the video feed (The widget that receives the images during run)
        self.video_label = ctk.CTkLabel(self.video_frame, text="", anchor="center")

        # Placeholder Label (shown initially and after stop)
        self.placeholder_label = ctk.CTkLabel(self.video_frame, text="Click 'Start System' to begin video feed...", text_color="white", anchor="center")
        self.placeholder_label.grid(row=0, column=0, sticky="nsew")  # visible initially

        # --- Control Panel (Column 1) ---
        self.control_panel = ctk.CTkFrame(self)
        self.control_panel.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        # Widgets in Control Panel
        ctk.CTkLabel(self.control_panel, text="SafeDrive AI\nDriver Drowsiness Detection System", font=ctk.CTkFont(size=20, weight="bold")).pack(pady=10)

        self.status_label = ctk.CTkLabel(self.control_panel, text="STATUS: IDLE", text_color="gray", font=ctk.CTkFont(size=18, weight="bold"))
        self.status_label.pack(pady=(10, 5))

        self.ear_label = ctk.CTkLabel(self.control_panel, text=f"EAR: 0.000", font=ctk.CTkFont(size=16))
        self.ear_label.pack(pady=5)

        ctk.CTkLabel(self.control_panel, text="--- Configuration ---").pack(pady=(20, 5))

        # EAR Threshold Slider and label
        self.ear_thresh_label = ctk.CTkLabel(self.control_panel, text=f"EAR Threshold: {EYE_AR_THRESH}", anchor="w")
        self.ear_thresh_label.pack(fill="x", padx=20)
        self.ear_slider = ctk.CTkSlider(self.control_panel, from_=0.15, to=0.35, number_of_steps=20, command=self.update_ear_threshold)
        self.ear_slider.set(EYE_AR_THRESH)
        self.ear_slider.pack(pady=5, padx=20)

        # Frame Counter Slider and label
        self.frame_thresh_label = ctk.CTkLabel(self.control_panel, text=f"Frames to Close: {EYE_AR_CONSEC_FRAMES}", anchor="w")
        self.frame_thresh_label.pack(fill="x", padx=20)
        self.frame_slider = ctk.CTkSlider(self.control_panel, from_=10, to=40, number_of_steps=30, command=self.update_frame_threshold)
        self.frame_slider.set(EYE_AR_CONSEC_FRAMES)
        self.frame_slider.pack(pady=5, padx=20)

        # Start/Stop Button
        self.start_button = ctk.CTkButton(self.control_panel, text="Start System", command=self.start_system, fg_color="green", hover_color="#006400")
        self.start_button.pack(pady=(30, 10), fill='x', padx=20)

        self.stop_button = ctk.CTkButton(self.control_panel, text="Stop System", command=self.stop_system, fg_color="red", hover_color="#8b0000", state="disabled")
        self.stop_button.pack(pady=10, fill='x', padx=20)

        # Bind the window close event to cleanup
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    # --- 6. CONTROL METHODS ---

    def update_ear_threshold(self, value):
        global EYE_AR_THRESH
        EYE_AR_THRESH = round(value, 2)
        try:
            self.ear_thresh_label.configure(text=f"EAR Threshold: {EYE_AR_THRESH}")
        except Exception:
            pass

    def update_frame_threshold(self, value):
        global EYE_AR_CONSEC_FRAMES
        EYE_AR_CONSEC_FRAMES = int(value)
        try:
            self.frame_thresh_label.configure(text=f"Frames to Close: {EYE_AR_CONSEC_FRAMES}")
        except Exception:
            pass

    def start_system(self):
        global IS_RUNNING
        # Pre-check Dlib models
        if self.detector is None or self.predictor is None:
            self.placeholder_label.configure(text="ERROR: Dlib Models Failed to Load.", text_color="red")
            return

        if not IS_RUNNING:
            # Hide the placeholder and show the clean video label
            self.placeholder_label.grid_forget()
            self.video_label.grid(row=0, column=0, sticky="nsew")
            self.video_label.configure(text="")  # ensure no residual text is drawn

            # explicit clear any previous image reference
            try:
                self.video_label.configure(image=None)
            except Exception:
                pass
            if hasattr(self.video_label, "image"):
                try:
                    self.video_label.image = None
                except Exception:
                    self.video_label.image = None
            gc.collect()

            self.video_thread = VideoProcessor(self.detector, self.predictor, self.video_label, self.status_label, self.ear_label, display_size=(600, 400))
            self.video_thread.start()

            self.start_button.configure(state="disabled", fg_color="gray")
            self.stop_button.configure(state="normal", fg_color="red")
            self.status_label.configure(text="STATUS: Starting...", text_color="yellow")
            print("System started.")

    def stop_system(self):
        global IS_RUNNING
        if IS_RUNNING and self.video_thread:
            print("Attempting to stop video thread...")

            # Ask the worker to stop and try to join briefly (do NOT block the UI)
            self.video_thread.stop()
            self.video_thread.join(timeout=1.0)

            if self.video_thread.is_alive():
                print("Warning: video thread did not stop within timeout — proceeding with UI cleanup anyway.")

            # Schedule GUI cleanup on the main thread (safe)
            def _cleanup_ui():
                try:
                    self.video_label.grid_forget()
                except Exception:
                    pass

                try:
                    self.video_label.configure(image=None)
                except Exception:
                    pass

                if hasattr(self.video_label, 'image'):
                    try:
                        self.video_label.image = None
                    except Exception:
                        self.video_label.image = None

                try:
                    gc.collect()
                except Exception:
                    pass

                try:
                    self.placeholder_label.grid(row=0, column=0, sticky="nsew")
                except Exception:
                    pass

                try:
                    self.status_label.configure(text="STATUS: STOPPED", text_color="gray")
                    self.ear_label.configure(text="EAR: 0.000")
                except Exception:
                    pass

                try:
                    self.start_button.configure(state="normal", fg_color="green")
                    self.stop_button.configure(state="disabled", fg_color="gray")
                except Exception:
                    pass

                print("System stopped and video display reset.")

            self.after(0, _cleanup_ui)

            # free thread reference; worker will finish if still running
            self.video_thread = None
            IS_RUNNING = False

    def on_closing(self):
        # Ensure the video thread is stopped when the window closes
        self.stop_system()
        # give the UI a tiny moment for scheduled cleanup to run
        time.sleep(0.05)
        self.destroy()

# --- 7. RUN APPLICATION ---
if __name__ == "__main__":
    if not os.path.exists(PREDICTOR_PATH):
        print("ERROR: Dlib predictor file not found.")
        print("Download 'shape_predictor_68_face_landmarks.dat' and place it in the same directory.")
    elif not os.path.exists(ALARM_SOUND_PATH):
        print(f"WARNING: Alarm sound '{ALARM_SOUND_PATH}' not found. Alarm will not play.")

    app = DrowsinessApp()
    app.mainloop()
