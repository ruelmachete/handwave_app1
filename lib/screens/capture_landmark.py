import cv2
import mediapipe as mp
import numpy as np
import os

# -------- CONFIGURATION --------
gestures = ['A', 'B', 'C']  # replace with your gestures
sequence_length = 30  # frames per sequence
samples_per_gesture = 100  # sequences per gesture
data_path = 'data'  # folder to save .npy files
os.makedirs(data_path, exist_ok=True)

# -------- MEDIA PIPE SETUP --------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

# -------- HELPER FUNCTION --------
def extract_landmarks(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        # Flatten 21 landmarks (x, y, z)
        return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
    else:
        return None

# -------- MAIN LOOP --------
cap = cv2.VideoCapture(0)

for gesture in gestures:
    print(f"Prepare to perform gesture '{gesture}'")
    input("Press Enter when ready...")

    sequences = []
    for seq in range(samples_per_gesture):
        print(f"Recording sequence {seq + 1}/{samples_per_gesture}...")
        frames = []
        while len(frames) < sequence_length:
            ret, frame = cap.read()
            if not ret:
                continue

            # Flip horizontally to correct inverted camera
            frame = cv2.flip(frame, 1)

            # Extract landmarks
            lm = extract_landmarks(frame)
            if lm is not None:
                frames.append(lm)

            # Show live camera
            cv2.putText(frame, f'Sequence {seq+1}/{samples_per_gesture}', (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.imshow('Capture Gestures', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Save one sequence
        sequences.append(np.array(frames))

    # Save all sequences for the gesture
    sequences = np.array(sequences)  # shape: (samples, sequence_length, 63)
    np.save(os.path.join(data_path, f'{gesture}.npy'), sequences)
    print(f"Saved {gesture}.npy with shape {sequences.shape}")

cap.release()
cv2.destroyAllWindows()
print("All gestures recorded successfully!")
