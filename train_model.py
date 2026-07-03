import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

# Data path aur actions
DATA_PATH = './MP_Data'
actions = ['perfect', 'dislike', 'callme', 'peace']
sequence_length = 30

X = []  # Input (landmarks)
y = []  # Output (word labels)

print("📂 Data load ho raha hai...")
for label, action in enumerate(actions):
    action_path = os.path.join(DATA_PATH, action)
    for seq_file in os.listdir(action_path):
        if seq_file.endswith('.npy'):
            seq_data = np.load(os.path.join(action_path, seq_file))
            X.append(seq_data)
            y.append(label)

X = np.array(X)
y = np.array(y)

print(f"✅ Total sequences loaded: {len(X)}")
print(f"✅ Har sequence ka shape: {X[0].shape}")

# One-hot encoding (labels ko 0,1,2 mein convert karo)
y = to_categorical(y, num_classes=len(actions))

# Train aur Test data mein split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------- LSTM Model Building ----------------
model = Sequential([
    LSTM(64, return_sequences=True, activation='relu', 
         input_shape=(sequence_length, X.shape[2])),  # X.shape[2] = 63 points
    LSTM(128, return_sequences=True, activation='relu'),
    LSTM(64, return_sequences=False, activation='relu'),
    Dense(64, activation='relu'),
    Dropout(0.5),  # Overfitting se bachne ke liye
    Dense(len(actions), activation='softmax')  # 3 words ke liye 3 neurons
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("🧠 Model ka structure:")
model.summary()

print("🏋️ Training start ho rahi hai (is mein 5-10 minute lagein ge)...")
history = model.fit(X_train, y_train, 
                    epochs=50, 
                    batch_size=16, 
                    validation_data=(X_test, y_test))

# Model ko save karein
model.save('models/action_model.h5')
print("✅ Model save ho gaya 'models/action_model.h5' mein!")

# Accuracy ka graph save karein (Report ke liye zaroori)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Model Accuracy Graph')
plt.savefig('accuracy_graph.png')
print("📊 Accuracy graph save ho gaya 'accuracy_graph.png'")
plt.show()