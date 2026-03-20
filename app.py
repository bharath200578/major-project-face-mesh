import cv2
import mediapipe as mp
import numpy as np
import math



# -----------------------------
# Initialize MediaPipe
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

# -----------------------------
# Blink Detection Parameters
# -----------------------------
EAR_THRESHOLD = 0.30
EAR_CONSEC_FRAMES =3

blink_counter = 0
frame_counter = 0

# -----------------------------
# Mouth Detection Parameters
# -----------------------------
MOUTH_AR_THRESHOLD = 0.7
mouth_open_frames = 0
mouth_closed_frames = 0

# -----------------------------
# Head Pose Parameters
# -----------------------------
face_model_3d = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-165.0, 170.0, -135.0),
    (165.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)

mp_face_landmark_ids = [1, 152, 33, 263, 61, 291]

YAW_THRESHOLD = 15
PITCH_THRESHOLD =20

# -----------------------------
# Helper Functions
# -----------------------------
def get_ear(landmarks, eye_indices, img_w, img_h):

    p1 = landmarks[eye_indices[0]]
    p2 = landmarks[eye_indices[1]]
    p3 = landmarks[eye_indices[2]]
    p4 = landmarks[eye_indices[3]]
    p5 = landmarks[eye_indices[4]]
    p6 = landmarks[eye_indices[5]]

    p1_px = (int(p1.x * img_w), int(p1.y * img_h))
    p2_px = (int(p2.x * img_w), int(p2.y * img_h))
    p3_px = (int(p3.x * img_w), int(p3.y * img_h))
    p4_px = (int(p4.x * img_w), int(p4.y * img_h))
    p5_px = (int(p5.x * img_w), int(p5.y * img_h))
    p6_px = (int(p6.x * img_w), int(p6.y * img_h))

    A = math.dist(p2_px, p6_px)
    B = math.dist(p3_px, p5_px)
    C = math.dist(p1_px, p4_px)

    ear = (A + B) / (2.0 * C + 1e-6)
    return ear


def get_mar(landmarks, mouth_indices, img_w, img_h):

    p1 = landmarks[mouth_indices[0]]
    p2 = landmarks[mouth_indices[1]]
    p3 = landmarks[mouth_indices[2]]
    p4 = landmarks[mouth_indices[3]]

    p1_px = (int(p1.x * img_w), int(p1.y * img_h))
    p2_px = (int(p2.x * img_w), int(p2.y * img_h))
    p3_px = (int(p3.x * img_w), int(p3.y * img_h))
    p4_px = (int(p4.x * img_w), int(p4.y * img_h))

    A = math.dist(p1_px, p2_px)
    B = math.dist(p3_px, p4_px)

    mar = A / (B + 1e-6)
    return mar


# -----------------------------
# Start Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

# Camera Matrix for Head Pose
focal_length = frame_width
center = (frame_width / 2, frame_height / 2)

camera_matrix = np.array([
    [focal_length, 0, center[0]],
    [0, focal_length, center[1]],
    [0, 0, 1]
], dtype="double")

dist_coeffs = np.zeros((4, 1))

print("Starting Face Mesh Analyzer...")
print("Press ESC to exit.")

# -----------------------------
# Main Loop
# -----------------------------
while cap.isOpened():

    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image)

    right_panel = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)

    face_status = "No Face"
    mouth_status = "-"
    head_direction_text = "-"

    if results.multi_face_landmarks:

        face_status = "Detected"

        for face_landmarks in results.multi_face_landmarks:

            mp_drawing.draw_landmarks(
                image=right_panel,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec
            )

            landmarks = face_landmarks.landmark
            # -------- Blink Detection --------
            left_eye = [33, 160, 158, 133, 153, 144]
            right_eye = [362, 387, 385, 263, 373, 380]

            left_ear = get_ear(landmarks, left_eye, frame_width, frame_height)
            right_ear = get_ear(landmarks, right_eye, frame_width, frame_height)

            avg_ear = (left_ear + right_ear) / 2

            if avg_ear < EAR_THRESHOLD:
                frame_counter += 1
            else:
                if frame_counter >= EAR_CONSEC_FRAMES:
                    blink_counter += 1
                frame_counter = 0

            # -------- Mouth Detection --------
            mouth_idx = [13, 14, 61, 291]
            mar = get_mar(landmarks, mouth_idx, frame_width, frame_height)

            if mar > MOUTH_AR_THRESHOLD:
                mouth_status = "Open"
            else:
                mouth_status = "Closed"

            # -------- Head Pose --------
            image_points = np.zeros((6, 2), dtype=np.float64)

            for i, idx in enumerate(mp_face_landmark_ids):
                point = landmarks[idx]
                image_points[i] = (point.x * frame_width, point.y * frame_height)

            success, rotation_vector, translation_vector = cv2.solvePnP(
                face_model_3d,
                image_points,
                camera_matrix,
                dist_coeffs
            )

            if success:

                rmat, _ = cv2.Rodrigues(rotation_vector)

                proj_matrix = np.hstack((rmat, translation_vector))

                _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)

                pitch, yaw, roll = euler_angles.flatten()

                if yaw > YAW_THRESHOLD:
                    head_direction_text = "Left"

                elif yaw < -YAW_THRESHOLD:
                    head_direction_text = "Right"

                elif pitch > PITCH_THRESHOLD:
                    head_direction_text = "Up"

                elif pitch < -PITCH_THRESHOLD:
                    head_direction_text = "Down"

                else:
                    head_direction_text = "Forward"
    # -----------------------------
    # Overlay Text
    # -----------------------------
    cv2.putText(right_panel, f"Face: {face_status}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)

    cv2.putText(right_panel, f"Blinks: {blink_counter}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)

    cv2.putText(right_panel, f"Mouth: {mouth_status}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)

    cv2.putText(right_panel, f"Head: {head_direction_text}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0),2)

    combined = np.hstack((frame, right_panel))

    cv2.imshow("Face Mesh Analyzer", combined)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()

print("Program closed.")