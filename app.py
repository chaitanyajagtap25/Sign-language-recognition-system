from flask import Flask, render_template, request, redirect, session, Response, jsonify
from pymongo import MongoClient
from werkzeug.security import generate_password_hash, check_password_hash
import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
from cvzone.HandTrackingModule import HandDetector

app = Flask(__name__)
app.secret_key = "your_secret_key"

# ---------- MongoDB Setup ----------
client = MongoClient("mongodb://localhost:27017/")
db = client.SignLanguageDB
users_collection = db.users
history_collection = db.history

# ---------- Sign Language Model ----------
MODEL_PATH = "model.h5"
IMG_SIZE = 224
offset = 20

model = load_model(MODEL_PATH)
labels = sorted(os.listdir("Dataset"))

detector = HandDetector(maxHands=1)
cap = None
camera_on = False

# Store last prediction
last_prediction = {"text": "", "accuracy": 0}


# ---------------- HOME ----------------
@app.route("/")
def home():
    if "user" in session:
        return redirect("/dashboard")
    return redirect("/login")


# ---------------- REGISTER ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        email = request.form["email"]
        password = generate_password_hash(request.form["password"])

        if users_collection.find_one({"email": email}):
            return "Email already registered!"

        users_collection.insert_one({
            "username": username,
            "email": email,
            "password": password
        })

        return redirect("/login")

    return render_template("register.html")


# ---------------- LOGIN ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        user = users_collection.find_one({"email": email})

        if user and check_password_hash(user["password"], password):
            session["user"] = user["username"]
            return redirect("/dashboard")

        return "Invalid credentials!"

    return render_template("login.html")


# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.pop("user", None)
    global camera_on, cap
    camera_on = False
    if cap:
        cap.release()
    return redirect("/login")


# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/login")

    video_url = "/video_feed" if camera_on else ""
    return render_template("dashboard.html",
                           user=session["user"],
                           video_url=video_url)


# ---------------- PROFILE ----------------
@app.route("/profile", methods=["GET", "POST"])
def profile():
    if "user" not in session:
        return redirect("/login")

    user = users_collection.find_one({"username": session["user"]})

    if request.method == "POST":
        new_password = request.form["password"]
        if new_password.strip() != "":
            hashed = generate_password_hash(new_password)
            users_collection.update_one(
                {"username": session["user"]},
                {"$set": {"password": hashed}}
            )
            message = "Password updated successfully!"
            return render_template("profile.html", user=user, message=message)

    return render_template("profile.html", user=user)


# ---------------- CAMERA START ----------------
@app.route("/start_camera")
def start_camera():
    global camera_on, cap

    if "user" not in session:
        return redirect("/login")

    if not camera_on:
        cap = cv2.VideoCapture(0)

        # --- IMPROVED CAMERA QUALITY ---
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)   # HD
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

        camera_on = True

    return redirect("/dashboard")


# ---------------- CAMERA STOP ----------------
@app.route("/stop_camera")
def stop_camera():
    global camera_on, cap
    if cap:
        cap.release()
    camera_on = False
    return redirect("/dashboard")


# ---------------- SEND PREDICTION ----------------
@app.route("/get_prediction")
def get_prediction():
    return jsonify(last_prediction)


# ---------------- VIDEO FEED ----------------
def generate_frames():
    global cap, last_prediction

    while camera_on:
        success, img = cap.read()
        if not success:
            break

        # --- SHARPEN IMAGE FOR BETTER PREDICTION ---
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = cv2.addWeighted(img, 1.5, img, -0.2, 0)

        hands, img = detector.findHands(img)

        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']

            y1, y2 = max(0, y - offset), min(img.shape[0], y + h + offset)
            x1, x2 = max(0, x - offset), min(img.shape[1], x + w + offset)

            imgCrop = img[y1:y2, x1:x2].copy()

            if imgCrop.size != 0:
                img_resized = cv2.resize(imgCrop, (IMG_SIZE, IMG_SIZE))
                img_resized = img_resized.astype("float32") / 255.0
                img_resized = np.expand_dims(img_resized, axis=0)

                pred = model.predict(img_resized)[0]
                idx = np.argmax(pred)
                confidence = float(pred[idx] * 100)
                predicted_class = labels[idx]

                last_prediction = {
                    "text": predicted_class,
                    "accuracy": confidence
                }

                cv2.putText(img,
                            f"{predicted_class} ({confidence:.2f}%)",
                            (x1, y1 - 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 0), 2)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

        ret, buffer = cv2.imencode('.jpg', img)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route("/video_feed")
def video_feed():
    if "user" not in session or not camera_on:
        return redirect("/dashboard")
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------- RUN FLASK ----------------
if __name__ == "__main__":
    app.run(debug=True)
