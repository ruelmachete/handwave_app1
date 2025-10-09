# train_classifier.py
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, TimeDistributed, Bidirectional
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Load all gesture data
gestures = ['A', 'B', 'C']  # same as in Step 1
X = []
y = []

for idx, gesture in enumerate(gestures):
    data = np.load(f"data/{gesture}.npy")  # shape: (samples, sequence_length, 63)
    X.append(data)
    y.append(np.full((data.shape[0],), idx))

X = np.concatenate(X, axis=0)
y = np.concatenate(y, axis=0)
y_cat = to_categorical(y, num_classes=len(gestures))

# Split train/val
X_train, X_val, y_train, y_val = train_test_split(X, y_cat, test_size=0.15, random_state=42, stratify=y)

# Model
T, D = X.shape[1], X.shape[2]  # sequence_length, features per frame
inp = Input(shape=(T, D))
x = TimeDistributed(Dense(128, activation='relu'))(inp)
x = Bidirectional(LSTM(128, return_sequences=True))(x)
x = Bidirectional(LSTM(64))(x)
x = Dense(128, activation='relu')(x)
out = Dense(len(gestures), activation='softmax')(x)

model = Model(inp, out)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Train
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, batch_size=32)

# Save model
model.save('gesture_classifier.h5')
print("Saved gesture_classifier.h5!")
