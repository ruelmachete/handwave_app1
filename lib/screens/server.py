import asyncio
import websockets
import json
import numpy as np
import tensorflow as tf
import cv2
import base64
import mediapipe as mp
import sys
import collections
import traceback
import os

# --- Configuration ---
MODEL_PATH = "gesture_classifier.h5"
SEQUENCE_LENGTH = 30
NUM_FEATURES = 63  # 21 landmarks * 3 coordinates (x, y, z)
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8765

# Global storage for the landmark sequence per connection
client_sequences = collections.defaultdict(lambda: collections.deque(maxlen=SEQUENCE_LENGTH))

# --- Setup: Model and Labels ---
try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at: {os.path.abspath(MODEL_PATH)}")

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    labels = [chr(i) for i in range(65, 91)]  # A-Z
    print(f"✅ TensorFlow Model '{MODEL_PATH}' loaded successfully.")
except Exception as e:
    print(f"❌ ERROR: Failed to load model '{MODEL_PATH}'. Ensure file exists and dependencies are correct.")
    print(f"Details: {e}")
    sys.exit(1)

# --- Setup: MediaPipe Hand Detector ---
try:
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.4
    )
    print("✅ MediaPipe Hand Detector initialized.")
except Exception as e:
    print(f"❌ ERROR: Failed to initialize MediaPipe Hands.")
    print(f"Details: {e}")
    sys.exit(1)

# --- Utility Function ---
def extract_landmarks(results):
    if not results.multi_hand_landmarks:
        return None
    hand_landmarks = results.multi_hand_landmarks[0]
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x, lm.y, lm.z])
    return landmarks if len(landmarks) == NUM_FEATURES else None

# --- Main WebSocket Handler ---
async def handle_client(websocket, path=None):
    client_addr = websocket.remote_address
    print(f"\n🔗 Client connected from: {client_addr}")

    # 👋 Send welcome message right away
    await websocket.send(json.dumps({
        "hand_detected": False,
        "prediction": "👋 Connected to HandWave Server"
    }))

    sequence = client_sequences[client_addr]

    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                base64_img_data = data.get("image", "")
            except json.JSONDecodeError:
                await websocket.send(json.dumps({
                    "hand_detected": False,
                    "prediction": "🚨 SERVER ERROR: Bad JSON format"
                }))
                continue

            if not base64_img_data:
                await websocket.send(json.dumps({
                    "hand_detected": False,
                    "prediction": "🚨 SERVER ERROR: Empty image data"
                }))
                continue

            if ',' in base64_img_data:
                base64_img_data = base64_img_data.split(',')[1]

            try:
                img_bytes = base64.b64decode(base64_img_data)
                np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if frame is None:
                    await websocket.send(json.dumps({
                        "hand_detected": False,
                        "prediction": "🚨 SERVER ERROR: Corrupt Image"
                    }))
                    continue
            except Exception as e:
                await websocket.send(json.dumps({
                    "hand_detected": False,
                    "prediction": f"🚨 SERVER ERROR: Decode Error {str(e)}"
                }))
                continue

            try:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_frame)
                landmarks = extract_landmarks(results)
            except Exception as e:
                await websocket.send(json.dumps({
                    "hand_detected": False,
                    "prediction": f"🚨 SERVER ERROR: MediaPipe {str(e)}"
                }))
                continue

            if landmarks is None:
                sequence.clear()
                await websocket.send(json.dumps({
                    "hand_detected": False,
                    "prediction": "✋ Place your hand in view to start."
                }))
                continue

            sequence.append(landmarks)

            if len(sequence) < SEQUENCE_LENGTH:
                await websocket.send(json.dumps({
                    "hand_detected": True,
                    "prediction": f"Gathering frames... ({len(sequence)}/{SEQUENCE_LENGTH})"
                }))
                continue

            X = np.array(sequence).reshape(1, SEQUENCE_LENGTH, NUM_FEATURES)
            pred = model.predict(X, verbose=0)
            pred_label = labels[np.argmax(pred)]

            sequence.clear()
            print(f"✅ Prediction: {pred_label}")

            await websocket.send(json.dumps({
                "hand_detected": True,
                "prediction": pred_label
            }))

    except websockets.exceptions.ConnectionClosed as e:
        print(f"✖️ Client disconnected: {client_addr} (Code: {e.code})")
    finally:
        print(f"🧼 Cleaning up resources for {client_addr}")
        if client_addr in client_sequences:
            del client_sequences[client_addr]

async def main():
    print(f"🚀 Server starting on ws://{SERVER_HOST}:{SERVER_PORT}")
    async with websockets.serve(handle_client, SERVER_HOST, SERVER_PORT, max_size=None):
        await asyncio.Future()

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    asyncio.run(main())
