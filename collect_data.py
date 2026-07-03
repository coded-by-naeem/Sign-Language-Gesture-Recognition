import cv2
import mediapipe as mp
import numpy as np
import os

# MediaPipe ko setup karein (Haath ki haddiyan nikalne ke liye)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Hum kis kis word ko detect karenge
actions = ['perfect', 'dislike', 'callme', 'peace']
DATA_PATH = './MP_Data'

# Har word ke liye folder banayein
for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path):
        os.makedirs(action_path)

# Parameters
sequence_length = 30  # Har gesture ki 30 frames capture hongi
total_sequences = 30  # Har word ki 30 videos capture hongi

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera open nahi ho raha! Webcam check karein.")
    exit()

print("""
================= DATA COLLECTION START =================
Instructions:
1. Apna haath camera ke saamne rakhein.
2. Jab screen par 'hello' likhe, toh 'hello' ka gesture karein aur 's' press karein.
3. Phir 'thanks' ke liye 's' press karein.
4. Har gesture ke liye 30 sequences capture hongi.
5. 'q' press karein to exit.
=========================================================
""")

for action in actions:
    for sequence in range(total_sequences):
        # Wait for user to get ready
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f'Ready for: {action} | Sequence: {sequence+1}/{total_sequences}', 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, 'Press "s" to start recording', (10, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow('Data Collection', frame)
            if cv2.waitKey(1) & 0xFF == ord('s'):
                break
            elif cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                exit()

        # Ab recording start hogi (30 frames)
        keypoints_sequence = []
        for frame_num in range(sequence_length):
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            
            # Agar haath mil gaya toh uske 21 points (x,y,z) nikaalo
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    keypoints = []
                    for lm in hand_landmarks.landmark:
                        keypoints.extend([lm.x, lm.y, lm.z])
                    keypoints_sequence.append(keypoints)
                    # Haath par dots draw karein (dikhta acha hai)
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            else:
                # Agar haath nahi mila toh sab coordinates 0 kar do (taake program crash na ho)
                keypoints_sequence.append([0.0]*63)
            
            # Screen par progress dikhayein
            cv2.putText(frame, f'Recording: {action} | Frame: {frame_num+1}/{sequence_length}', 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow('Data Collection', frame)
            cv2.waitKey(50)  # 50 millisecond ka delay
        
        # 30 frames complete hone par save karein
        if len(keypoints_sequence) == sequence_length:
            np.save(os.path.join(DATA_PATH, action, f"{sequence}.npy"), 
                    np.array(keypoints_sequence))
            print(f"✅ Saved: {action} | Sequence {sequence+1}/{total_sequences}")
        else:
            print(f"❌ Error: {action} sequence {sequence+1} sahi se capture nahi hui, dobara karein.")

cap.release()
cv2.destroyAllWindows()
print("🎉 Data Collection Complete! Ab model train karein.")