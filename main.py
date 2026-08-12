import cv2
import threading
import logging
import time
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from detector import detect_objects
from tracker import update_tracker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================
# CAMERA STATE
# ==============================

camera = None
camera_running = False
camera_lock = threading.Lock()

# ==============================
# INFERENCE STATE
# ==============================

inference_thread = None
inference_running = False
latest_frame = None
latest_tracks = []
frame_lock = threading.Lock()


# ==============================
# STATISTICS
# ==============================

stats = {
    "status": "Stopped",
    "total_objects": 0,
    "active_tracks": 0,
    "persons": 0,
    "cars": 0,
    "other_objects": 0,
    "fps": 0.0
}

def reset_stats(status="Stopped"):
    stats["status"] = status
    stats["total_objects"] = 0
    stats["active_tracks"] = 0
    stats["persons"] = 0
    stats["cars"] = 0
    stats["other_objects"] = 0
    stats["fps"] = 0.0


# ==============================
# START CAMERA
# ==============================

def start_camera():
    global camera, camera_running, inference_thread, inference_running, latest_frame, latest_tracks

    with camera_lock:
        if camera_running and camera is not None:
            logger.info("Camera is already running.")
            return

        logger.info("Initializing camera...")
        # Use CAP_DSHOW on Windows to avoid massive initialization delays
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not camera.isOpened():
            camera = None
            camera_running = False
            reset_stats("Error")
            logger.error("Failed to open camera.")
            raise Exception("Unable to access webcam")

        camera_running = True
        
        # Reset inference state
        with frame_lock:
            latest_frame = None
            latest_tracks = []
            
        stats["status"] = "Live"
        logger.info("Camera started successfully.")
        
        # Start inference worker
        inference_running = True
        inference_thread = threading.Thread(target=inference_worker, daemon=True)
        inference_thread.start()

# ==============================
# STOP CAMERA
# ==============================

def stop_camera():
    global camera, camera_running, inference_running, inference_thread, latest_frame, latest_tracks

    with camera_lock:
        if not camera_running:
            return

        logger.info("Stopping camera...")
        camera_running = False
        inference_running = False

        if camera is not None:
            camera.release()
            camera = None
            
        if inference_thread is not None:
            inference_thread.join(timeout=1.0)
            inference_thread = None
            
        with frame_lock:
            latest_frame = None
            latest_tracks = []

        reset_stats("Stopped")
        logger.info("Camera stopped.")


# ==============================
# INFERENCE WORKER
# ==============================

def inference_worker():
    global inference_running, latest_frame, latest_tracks, stats
    
    prev_time = time.time()
    
    while inference_running:
        with frame_lock:
            frame_to_process = latest_frame.copy() if latest_frame is not None else None
            
        if frame_to_process is None:
            time.sleep(0.01)
            continue
            
        # ==========================
        # YOLO DETECTION
        # ==========================
        try:
            detections = detect_objects(frame_to_process)
        except Exception as e:
            logger.error(f"Detection error: {e}")
            detections = []

        # ==========================
        # DEEPSORT TRACKING
        # ==========================
        try:
            tracks = update_tracker(detections, frame_to_process)
        except Exception as e:
            logger.error(f"Tracking error: {e}")
            tracks = []
            
        with frame_lock:
            latest_tracks = tracks

        # ==========================
        # STATISTICS
        # ==========================
        stats["total_objects"] = len(detections)
        stats["active_tracks"] = len(tracks)

        persons = 0
        cars = 0

        for detection in detections:
            # Format: {"bbox": [x1,y1,x2,y2], "confidence": conf, "class_id": id, "class_name": name}
            class_name = detection.get("class_name", "")

            if class_name == "person":
                persons += 1
            elif class_name in ["car", "truck", "bus"]:
                cars += 1

        stats["persons"] = persons
        stats["cars"] = cars
        stats["other_objects"] = max(0, len(detections) - persons - cars)
        
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0.0
        prev_time = current_time
        stats["fps"] = round(fps, 1)


# ==============================
# VIDEO GENERATOR
# ==============================

def generate_frames():
    global camera, camera_running, latest_frame, latest_tracks

    while True:
        with camera_lock:
            if not camera_running or camera is None:
                break
            
            success, frame = camera.read()

        if not success:
            logger.warning("Failed to read frame from camera.")
            time.sleep(0.01)
            continue

        # Resize to 640x480 for consistent processing speed
        frame = cv2.resize(frame, (640, 480))
        
        with frame_lock:
            latest_frame = frame.copy()
            current_tracks = latest_tracks


        # ==========================
        # DRAW TRACKS
        # ==========================
        for track in current_tracks:
            track_id = track.get("id")
            x1, y1, x2, y2 = track.get("bbox", [0, 0, 0, 0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"ID: {track_id}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # ==========================
        # JPEG ENCODING
        # ==========================
        success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not success:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


# ==============================
# HOME
# ==============================

@app.get("/")
def home():
    return {"message": "Object Detection & Tracking API is running"}


# ==============================
# START API
# ==============================

@app.post("/camera/start")
def start():
    try:
        start_camera()
        return {"status": "success", "message": "Camera started successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==============================
# STOP API
# ==============================

@app.post("/camera/stop")
def stop():
    stop_camera()
    return {"status": "success", "message": "Camera stopped"}


# ==============================
# STATUS API
# ==============================

@app.get("/camera/status")
def get_camera_status():
    return {"status": stats["status"]}


# ==============================
# VIDEO API
# ==============================

@app.get("/video")
def video():
    if not camera_running:
        raise HTTPException(status_code=400, detail="Camera is not running")
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ==============================
# STATS API
# ==============================

@app.get("/stats")
def get_stats():
    return stats


# ==============================
# WARMUP MODEL
# ==============================

logger.info("Warming up YOLO model...")
try:
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detect_objects(dummy_frame)
    logger.info("Model warmup complete.")
except Exception as e:
    logger.error(f"Warmup failed: {e}")

