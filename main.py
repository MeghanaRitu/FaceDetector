import cv2
from camera import get_camera_stream
from face_detection import detect_faces
from feature_extraction import get_skin_tone

cap = get_camera_stream()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = detect_faces(frame)

    for (x, y, w, h) in faces:
        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Get skin tone
        tone = get_skin_tone(frame, x, y, w, h)
        if tone:
            cv2.putText(frame, f"Skin Tone: {tone}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Face & Skin Tone Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
