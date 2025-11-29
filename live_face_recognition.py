import os
import time
import cv2
import numpy as np
import face_recognition
import mediapipe as mp

KNOWN_FACES_DIR = "known_faces"
TOLERANCE = 0.5          # Lower is stricter for matching (0.4–0.6 typical)
FRAME_RESIZE_SCALE = 0.25  # Process smaller frame for speed

# Liveness / blink parameters
BLINK_EAR_THRESHOLD = 0.23   # Eye Aspect Ratio threshold to consider eye "closed"
BLINK_CONSEC_FRAMES = 3      # How many frames below threshold to count as a blink
LIVENESS_WINDOW_SEC = 5.0    # How long (seconds) to look for a blink
REQUIRED_BLINKS = 1          # At least this many blinks in window -> LIVE


def load_known_faces():
    encodings = []
    names = []

    if not os.path.isdir(KNOWN_FACES_DIR):
        print(f"[WARN] Directory '{KNOWN_FACES_DIR}' not found. No known faces loaded.")
        return encodings, names

    for filename in os.listdir(KNOWN_FACES_DIR):
        filepath = os.path.join(KNOWN_FACES_DIR, filename)
        if not os.path.isfile(filepath):
            continue

        name, ext = os.path.splitext(filename)
        if ext.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        image = face_recognition.load_image_file(filepath)
        face_encs = face_recognition.face_encodings(image)
        if len(face_encs) == 0:
            print(f"[WARN] No face found in {filepath}, skipping.")
            continue

        encodings.append(face_encs[0])
        names.append(name)
        print(f"[INFO] Loaded face for {name} from {filename}")

    return encodings, names


# ---- Mediapipe face mesh for blink-based liveness ----
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# These are indices for eye landmarks in MediaPipe's FaceMesh model (approx).
# Left eye and right eye groups (selected subset for simplicity).
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [263, 387, 385, 362, 380, 373]


def eye_aspect_ratio(landmarks, eye_indices, image_width, image_height):
    # Convert normalized landmarks [0,1] to pixel coordinates
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        x = int(lm.x * image_width)
        y = int(lm.y * image_height)
        pts.append((x, y))

    # We use a basic EAR approx: vertical / horizontal distance
    # indices: [0,1,2,3,4,5] loosely: [left, top1, bottom1, right, top2, bottom2]
    left = pts[0]
    right = pts[3]
    top_mid = ((pts[1][0] + pts[4][0]) // 2, (pts[1][1] + pts[4][1]) // 2)
    bottom_mid = ((pts[2][0] + pts[5][0]) // 2, (pts[2][1] + pts[5][1]) // 2)

    horiz_dist = np.linalg.norm(np.array(left) - np.array(right))
    vert_dist = np.linalg.norm(np.array(top_mid) - np.array(bottom_mid))

    if horiz_dist == 0:
        return 0.0

    return vert_dist / horiz_dist


def main():
    known_encodings, known_names = load_known_faces()

    video = cv2.VideoCapture(0)
    if not video.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    # Blink / liveness state
    blink_counter = 0
    total_blinks = 0
    liveness_window_start = time.time()

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        while True:
            ret, frame = video.read()
            if not ret:
                print("[ERROR] Failed to grab frame.")
                break

            # For recognition: work on a smaller RGB frame
            small_frame = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE_SCALE, fy=FRAME_RESIZE_SCALE)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            # Face recognition
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            names_in_frame = []
            for enc, (top, right, bottom, left) in zip(face_encodings, face_locations):
                if len(known_encodings) > 0:
                    matches = face_recognition.compare_faces(known_encodings, enc, TOLERANCE)
                    face_distances = face_recognition.face_distance(known_encodings, enc)
                    best_match_index = np.argmin(face_distances)
                    name = "Unknown"
                    if matches[best_match_index]:
                        name = known_names[best_match_index]
                else:
                    name = "Unknown"

                names_in_frame.append(name)

                # Scale face location back up to original frame size
                top *= int(1 / FRAME_RESIZE_SCALE)
                right *= int(1 / FRAME_RESIZE_SCALE)
                bottom *= int(1 / FRAME_RESIZE_SCALE)
                left *= int(1 / FRAME_RESIZE_SCALE)

                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.rectangle(frame, (left, bottom - 25), (right, bottom), (0, 255, 0), cv2.FILLED)
                cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX,
                            0.6, (0, 0, 0), 1)

            # Liveness (blink detection) – assume single main face
            h, w = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            is_live = False

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0].landmark

                left_ear = eye_aspect_ratio(face_landmarks, LEFT_EYE_IDX, w, h)
                right_ear = eye_aspect_ratio(face_landmarks, RIGHT_EYE_IDX, w, h)
                ear = (left_ear + right_ear) / 2.0

                # Count frames where EAR below threshold as "closed"
                if ear < BLINK_EAR_THRESHOLD:
                    blink_counter += 1
                else:
                    if blink_counter >= BLINK_CONSEC_FRAMES:
                        total_blinks += 1
                    blink_counter = 0

                # Sliding time window for liveness
                now = time.time()
                if now - liveness_window_start > LIVENESS_WINDOW_SEC:
                    # Decide liveness based on blinks in this window
                    is_live = total_blinks >= REQUIRED_BLINKS
                    # Reset window
                    liveness_window_start = now
                    total_blinks = 0
                else:
                    # While still in window, consider "live" if we've already blinked
                    is_live = total_blinks >= REQUIRED_BLINKS
            else:
                # No face landmarks – cannot determine, treat as not live
                is_live = False

            liveness_text = "LIVE PERSON" if is_live else "POSSIBLE PHOTO"
            color = (0, 255, 0) if is_live else (0, 0, 255)
            cv2.putText(frame, f"Liveness: {liveness_text}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            cv2.imshow("Face Recognition + Liveness", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()