import cv2

print("Running Stable Mask Detection...")

# Load detectors
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        roi_gray = gray[y:y+h, x:x+w]

        # Focus ONLY lower half (important fix)
        lower_face = roi_gray[h//2:h, 0:w]

        mouths = mouth_cascade.detectMultiScale(
            lower_face,
            scaleFactor=1.7,
            minNeighbors=25,
            minSize=(30, 30)
        )

        # ---- IMPROVED LOGIC ----
        if len(mouths) > 0:
            label = "No Mask - Please Wear Mask"
            color = (0, 0, 255)
        else:
            label = "Mask Detected"
            color = (0, 255, 0)

        # Draw box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Text
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Stable Mask Detection (Multi-Person)", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()