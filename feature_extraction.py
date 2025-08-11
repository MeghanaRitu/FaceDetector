import cv2
import numpy as np

def get_skin_tone(frame, x, y, w, h):
    face_roi = frame[y:y+h, x:x+w]

    if face_roi.size == 0:
        return None

    # Convert to LAB color space for better brightness separation
    lab = cv2.cvtColor(face_roi, cv2.COLOR_BGR2LAB)
    avg_lab = np.mean(lab.reshape(-1, 3), axis=0)  # Mean LAB color

    L, A, B = avg_lab
    if L > 180:
        return "Fair"
    elif L > 140:
        return "Medium"
    else:
        return "Deep"
