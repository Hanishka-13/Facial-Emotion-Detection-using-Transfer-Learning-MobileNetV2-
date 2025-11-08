import cv2
import numpy as np
import tensorflow as tf

# ============================
# 1. LOAD YOUR TRAINED MODEL
# ============================
# Make sure this file is in the same folder as your script
model = tf.keras.models.load_model("emotion_detector_mobilenetv2.h5", compile=False)

# Emotion labels (must match your training dataset order)
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# ============================
# 2. SETUP CAMERA & FACE DETECTOR
# ============================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Could not access the webcam.")
    exit()

print("🎥 Webcam started. Press 'q' to quit.")

# ============================
# 3. REAL-TIME LOOP
# ============================
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    # Convert to grayscale for detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Extract and preprocess face
        face = frame[y:y + h, x:x + w]
        if face.size == 0:
            continue

        face_resized = cv2.resize(face, (224, 224))
        face_resized = face_resized / 255.0
        face_resized = np.expand_dims(face_resized, axis=0)

        # Predict emotion
        preds = model.predict(face_resized, verbose=0)
        confidence = np.max(preds)
        emotion = emotion_labels[np.argmax(preds)]

        # Create label text (only one emotion shown)
        label = f"{emotion} ({confidence * 100:.1f}%)"

        # Display label on frame
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

    # Show result
    cv2.imshow("Real-Time Emotion Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ============================
# 4. CLEANUP
# ============================
cap.release()
cv2.destroyAllWindows()
print("✅ Webcam closed successfully.")
