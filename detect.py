import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

# Model load karein
model = load_model('models/action_model.h5')
actions = ['perfect', 'dislike', 'callme', 'peace']
sequence_length = 30

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera open nahi ho raha!")
    exit()

# Sequence buffer (last 30 frames yaad rakhne ke liye)
sequence = []
sentence = []  # Agar multiple words detect karein toh

print("""
🔥 REAL-TIME DETECTION STARTED!
- Apna haath camera ke saamne karein.
- 'hello', 'thanks', ya 'iloveyou' ka gesture karein.
- Screen par word likhta dikhega.
- 'q' press karein to band karein.
""")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    keypoints = []
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    
    # Agar haath mila toh sequence mein add karo, warna zeros bhar do
    if len(keypoints) == 63:
        sequence.append(keypoints)
    else:
        sequence.append([0.0]*63)
    
    # Sirf last 30 frames rakho
    sequence = sequence[-sequence_length:]
    
    # Agar 30 frames complete ho gaye toh prediction karo
    if len(sequence) == sequence_length:
        input_data = np.array(sequence).reshape(1, sequence_length, 63)
        prediction = model.predict(input_data, verbose=0)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        # Agar confidence 70% se zyada hai toh word dikhao
        if confidence > 70:
            word = actions[predicted_class]
            cv2.putText(frame, f'Gesture: {word}', (10, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            cv2.putText(frame, f'Confidence: {confidence:.1f}%', (10, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            # Sentence build karne ke liye (extra marks)
            if len(sentence) == 0 or sentence[-1] != word:
                sentence.append(word)
    
    # Sentence ko screen par dikhao
    cv2.putText(frame, ' '.join(sentence[-5:]), (10, 130), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow('AI Sign Language Translator', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()