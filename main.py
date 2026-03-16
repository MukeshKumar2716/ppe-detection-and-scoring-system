from flask import Flask, render_template, request, redirect, url_for, Response, session, jsonify
import cv2
import pygame
import threading
import time
import csv
import os
from datetime import datetime
from ultralytics import YOLO

app = Flask(__name__)
app.secret_key = "ppe_safety_secret_2024"

# ── Audio Setup ───────────────────────────────────────────────────────────────
pygame.mixer.init()
ALERT_SOUND_PATH = os.path.join("static", "alert.wav")
alert_sound = None
if os.path.exists(ALERT_SOUND_PATH):
    try:
        alert_sound = pygame.mixer.Sound(ALERT_SOUND_PATH)
    except Exception as e:
        print(f"Warning: Could not load alert sound: {e}")

# ── Model Setup ───────────────────────────────────────────────────────────────
MODEL_PATH = "ppe.pt" if os.path.exists("ppe.pt") else "yolov8n.pt"
try:
    model = YOLO(MODEL_PATH)
    print(f"Loaded model: {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# ── PPE Configuration ─────────────────────────────────────────────────────────
PPE_CLASSES = {
    0: "Hardhat",
    1: "Gloves",
    2: "Safety Vest",
    3: "Mask",
    4: "Shoes"
}

PREDEFINED_SCORES = {
    "construction": {"Hardhat": 30, "Safety Vest": 25, "Gloves": 15, "Mask": 10, "Shoes": 20},
    "electrical":   {"Hardhat": 20, "Gloves": 35, "Safety Vest": 10, "Mask": 10, "Shoes": 25},
    "carpentry":    {"Hardhat": 30, "Gloves": 25, "Safety Vest": 15, "Mask": 15, "Shoes": 15},
}

# ── Global Detection State ────────────────────────────────────────────────────
detection_state = {
    "running": False,
    "frame": None,
    "person_data": {},
    "alert_active": False,
    "last_alert_time": 0,
    "lock": threading.Lock()
}

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)


def compute_score(detected_ppe, selected_items, mode, category):
    if not selected_items:
        return 0
    if mode == "predefined" and category in PREDEFINED_SCORES:
        weights = PREDEFINED_SCORES[category]
        total = sum(weights.get(i, 0) for i in selected_items)
        earned = sum(weights.get(i, 0) for i in selected_items if i in detected_ppe)
        return round((earned / total * 100) if total > 0 else 0)
    else:
        earned = sum(1 for i in selected_items if i in detected_ppe)
        return round(earned / len(selected_items) * 100)


def log_results(person_data, mode, category, selected_items):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(LOG_DIR, f"detection_{timestamp}.csv")
    try:
        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Person", "Detected PPE", "Missing PPE", "Score", "Mode", "Category"])
            for pid, data in person_data.items():
                writer.writerow([
                    timestamp,
                    f"Person {pid}",
                    ", ".join(data.get("detected_ppe", [])),
                    ", ".join(data.get("missing", [])),
                    data.get("score", 0),
                    mode,
                    category or "custom"
                ])
    except Exception as e:
        print(f"Logging error: {e}")


# ── Detection Thread ──────────────────────────────────────────────────────────
def run_detection(mode, selected_items, category):
    if model is None:
        detection_state["running"] = False
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        detection_state["running"] = False
        return

    CONF_THRESHOLD = 0.4
    ALERT_COOLDOWN = 2.0

    while detection_state["running"]:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)
        current_time = time.time()

        persons = []
        ppe_items_found = []

        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = model.names[cls]
            if label == "person":
                persons.append({"box": (x1, y1, x2, y2)})
            elif label in [v for v in PPE_CLASSES.values()]:
                ppe_items_found.append({"name": label, "box": (x1, y1, x2, y2)})

        # Per-person PPE association
        person_data = {}
        if persons:
            for i, person in enumerate(persons):
                pid = i + 1
                detected_ppe = set()
                px1, py1, px2, py2 = person["box"]
                exp = 40
                pbox_exp = (px1 - exp, py1 - exp, px2 + exp, py2 + exp)
                for ppe in ppe_items_found:
                    if get_iou(pbox_exp, ppe["box"]) > 0.05:
                        detected_ppe.add(ppe["name"])
                missing = [item for item in selected_items if item not in detected_ppe]
                score = compute_score(detected_ppe, selected_items, mode, category)
                person_data[pid] = {
                    "detected_ppe": list(detected_ppe),
                    "missing": missing,
                    "score": score,
                    "box": person["box"]
                }
        else:
            # No person detected - global PPE check
            detected_ppe = {p["name"] for p in ppe_items_found}
            missing = [item for item in selected_items if item not in detected_ppe]
            score = compute_score(detected_ppe, selected_items, mode, category)
            person_data[1] = {
                "detected_ppe": list(detected_ppe),
                "missing": missing,
                "score": score,
                "box": None
            }

        # Draw annotations
        annotated = frame.copy()
        for i, person in enumerate(persons):
            x1, y1, x2, y2 = person["box"]
            pid = i + 1
            data = person_data.get(pid, {})
            score = data.get("score", 0)
            color = (0, 200, 100) if score >= 80 else (0, 165, 255) if score >= 50 else (0, 0, 220)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            lbl = f"Person {pid} | {score}%"
            cv2.rectangle(annotated, (x1, y1 - 28), (x1 + len(lbl) * 11, y1), color, -1)
            cv2.putText(annotated, lbl, (x1 + 3, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        for ppe in ppe_items_found:
            x1, y1, x2, y2 = ppe["box"]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (80, 220, 80), 2)
            cv2.putText(annotated, ppe["name"], (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 220, 80), 1)

        # Alert logic
        any_missing = any(len(d["missing"]) > 0 for d in person_data.values())
        if any_missing:
            if current_time - detection_state["last_alert_time"] > ALERT_COOLDOWN:
                if alert_sound:
                    alert_sound.play()
                detection_state["last_alert_time"] = current_time
            detection_state["alert_active"] = True
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], annotated.shape[0]), (0, 0, 220), 4)
            cv2.putText(annotated, "! MISSING PPE DETECTED", (10, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 220), 2)
        else:
            detection_state["alert_active"] = False

        with detection_state["lock"]:
            detection_state["frame"] = annotated.copy()
            detection_state["person_data"] = person_data

    cap.release()
    detection_state["running"] = False


# ── Video Stream ──────────────────────────────────────────────────────────────
def generate_frames():
    while detection_state["running"]:
        with detection_state["lock"]:
            frame = detection_state.get("frame")
        if frame is None:
            time.sleep(0.05)
            continue
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        time.sleep(0.03)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/select_mode", methods=["GET", "POST"])
def select_mode():
    if request.method == "POST":
        session["mode"] = request.form.get("mode")
        return redirect(url_for("category_selection") if session["mode"] == "predefined"
                        else url_for("custom_selection"))
    return render_template("select_mode.html")


@app.route("/category_selection", methods=["GET", "POST"])
def category_selection():
    if request.method == "POST":
        category = request.form.get("category")
        session["category"] = category
        session["selected_items"] = list(PREDEFINED_SCORES[category].keys())
        return redirect(url_for("detection"))
    return render_template("category_selection.html")


@app.route("/custom_selection", methods=["GET", "POST"])
def custom_selection():
    if request.method == "POST":
        selected = request.form.getlist("ppe_items")
        if not selected:
            return render_template("custom_selection.html",
                                   ppe_classes=PPE_CLASSES,
                                   error="Please select at least one PPE item.")
        session["selected_items"] = selected
        session["category"] = ""
        return redirect(url_for("detection"))
    return render_template("custom_selection.html", ppe_classes=PPE_CLASSES)


@app.route("/detection")
def detection():
    if "selected_items" not in session:
        return redirect(url_for("index"))
    if not detection_state["running"]:
        detection_state["running"] = True
        detection_state["person_data"] = {}
        detection_state["frame"] = None
        t = threading.Thread(
            target=run_detection,
            args=(session.get("mode"), session.get("selected_items", []), session.get("category", "")),
            daemon=True
        )
        t.start()
    return render_template("detection.html",
                           selected_items=session.get("selected_items", []),
                           mode=session.get("mode"),
                           category=session.get("category", ""))


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/detection_data")
def detection_data():
    with detection_state["lock"]:
        data = {
            str(pid): {
                "detected_ppe": d["detected_ppe"],
                "missing": d["missing"],
                "score": d["score"]
            }
            for pid, d in detection_state["person_data"].items()
        }
    return jsonify({
        "person_data": data,
        "alert_active": detection_state["alert_active"],
        "running": detection_state["running"]
    })


@app.route("/stop_detection", methods=["POST"])
def stop_detection():
    detection_state["running"] = False
    time.sleep(0.5)
    log_results(
        detection_state.get("person_data", {}),
        session.get("mode", "custom"),
        session.get("category", ""),
        session.get("selected_items", [])
    )
    return redirect(url_for("results"))


@app.route("/results")
def results():
    return render_template("results.html",
                           person_data=detection_state.get("person_data", {}),
                           mode=session.get("mode"),
                           category=session.get("category", ""),
                           selected_items=session.get("selected_items", []))


@app.route("/quit")
def quit_app():
    detection_state["running"] = False
    return render_template("quit.html")


if __name__ == "__main__":
    print("=" * 50)
    print("  PPE Safety Detection System")
    print("  Open browser at: http://127.0.0.1:5000/")
    print("=" * 50)
    app.run(debug=False, threaded=True)
