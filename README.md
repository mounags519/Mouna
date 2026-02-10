# Mouna
# This is my first Git Repository
import cv2 as cv 
import numpy as np
import mediapipe as mp 
import copy
import csv
from gtts import gTTS # For multilingual TTS fallback 
import os
import pyttsx3 # For local TTS 
from playsound import playsound 
from collections import deque 
import itertools
# --- 1. CONFIGURATION & DATA ---
# Language and Translation Data (Crucial for Multilingual Support) 
VOICES = {
"english": {"voice": "...", "path": "voices/english/"},
"kannada": {"voice": "...", "path": "voices/kannada/"},
"hindi": {"voice": "...", "path": "voices/hindi/"},
"bhojpuri": {"voice": "...", "path": "voices/bhojpuri/"} # Example config
}
# Only showing a subset of translations for brevity 
TRANSLATIONS = {
"english": {"hello": "hello", "peace": "peace", "ok": "ok"},
"kannada": {"hello": "ನಮಸ್ಕಾ ರ", "peace": "ಶಾಂತಿ", "ok": "ಸರಿ"},
"hindi": {"hello": "नमस्ते", "peace": "शTा ा ति", "ok": "ठीक है"},
"bhojpuri": {"hello": "प्रणTम", "peace": "शTा ा ति", "ok": "ठीक बT"}
}
selected_language = "english"
# Global variables for recognition stability/state 
history_length = 16
# --- 2. CORE UTILITY FUNCTIONS (Simplified) ---
def calc_landmark_list(image, landmarks):
"""Calculates landmark points in pixel coordinates."""
image_width, image_height = image.shape[1], image.shape[0] 
landmark_point = []
for landmark in landmarks.landmark:
landmark_x = min(int(landmark.x * image_width), image_width - 1) 
landmark_y = min(int(landmark.y * image_height), image_height - 1) 
landmark_point.append([landmark_x, landmark_y])
return landmark_point
def pre_process_landmark(landmark_list):
"""Converts landmark coordinates to relative and normalized values for ML input.""" 
temp_landmark_list = copy.deepcopy(landmark_list)
base_x, base_y = temp_landmark_list[0] 
for point in temp_landmark_list:
point[0] -= base_x 
point[1] -= base_y
temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list)) 
max_value = max(list(map(abs, temp_landmark_list)))
f max_value != 0:
temp_landmark_list = list(map(lambda n: n / max_value, temp_landmark_list)) 
return temp_landmark_list
def speak(text):
"""Handles text-to-speech using gTTS (for Indian languages) or pyttsx3.""" 
global selected_language
translated = TRANSLATIONS.get(selected_language, {}).get(text.lower(), text) 
print(f"[SPEAKING] Lang: {selected_language.capitalize()}, Text: '{translated}'") 
# gTTS Fallback map for specific languages (Example subset)
gtts_lang_map = { 
'tamil': 'ta',
'bangla': 'bn',
'bhojpuri': 'hi' # Uses Hindi TTS
}
ifselected_language in gtts_lang_map: 
try:
lang_code = gtts_lang_map[selected_language]
tts = gTTS(text=translated, lang=lang_code, slow=False) 
temp_file_path = "temp_speech.mp3" 
tts.save(temp_file_path)
playsound(temp_file_path)
if os.path.exists(temp_file_path): 
os.remove(temp_file_path)
return
except Exception as e:
print(f"gTTS failed for {selected_language}: {e}. Falling back to pyttsx3.") 
# pyttsx3 Default for other languages or gTTS failure
try:
engine = pyttsx3.init()
# Voice setting logic omitted for simplicity 
engine.say(translated)
engine.runAndWait()
except Exception as e:
print(f"Error during pyttsx3 generation: {e}")
# --- 3. ML Model Stubs (Actual class implementation omitted, assumed external) ---
# In a real setup, KeyPointClassifier and PointHistoryClassifier would be external
# classes loading TensorFlow Lite models (.tflite files). 
class KeyPointClassifier:
def _init_(self):
# Initialize TFLite interpreter and load model 
pass
def _call_(self, landmark_list):
# Run inference and return classification ID 
return 0 # Placeholder for 'hello'
class PointHistoryClassifier: 
def _init_(self):
# Initialize TFLite interpreter and load model 
pass
def _call_(self, point_history_list):
# Run inference and return classification ID
return 0 # Placeholder for a dynamic gesture
# --- 4. MAIN PROCESSING LOOP ---
def main_processing_loop(): 
# --- Initialization ---
cap = cv.VideoCapture(0) # Camera preparation (device 0) 
cap.set(cv.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 540)
mp_hands = mp.solutions.hands 
hands = mp_hands.Hands(
static_image_mode=False, 
max_num_hands=1, 
min_detection_confidence=0.7, 
min_tracking_confidence=0.5,
)
keypoint_classifier = KeyPointClassifier() 
# Read labels (e.g., 'hello', 'peace', 'ok')
with open('model/keypoint_classifier/keypoint_classifier_label.csv', encoding='utf-8-sig') as f: 
keypoint_classifier_labels = [row[0] for row in csv.reader(f)]
# Dynamic gesture components
point_history = deque(maxlen=history_length) 
# State tracking variables
last_spoken_text = "" 
stable_counter = 0
# --- Loop Start ---
while True:
ret, image = cap.read() 
if not ret: break
image = cv.flip(image, 1)
debug_image = copy.deepcopy(image) # Use for drawing/display 
# Process hand landmarks using MediaPipe
image = cv.cvtColor(image, cv.COLOR_BGR2RGB) 
results = hands.process(image)
if results.multi_hand_landmarks is not None:
for hand_landmarks, handedness in zip(results.multi_hand_landmarks, 
results.multi_handedness):
landmark_list = calc_landmark_list(debug_image, hand_landmarks) 
pre_processed_landmark_list = pre_process_landmark(landmark_list)
# --- Classification ---
hand_sign_id = keypoint_classifier(pre_processed_landmark_list) 
spoken_text = keypoint_classifier_labels[hand_sign_id]
# --- Stability Check and TTS Output ---
if spoken_text != last_spoken_text:
last_spoken_text = spoken_text 
stable_counter = 0
else:
stable_counter += 1
if stable_counter == 15: # Speak after 15 stable frames (0.5-1 second) 
speak(spoken_text)
stable_counter = 0
# Append index finger tip for dynamic gesture tracking (if applicable) 
if hand_sign_id == 2: # Assuming 2 is the 'pointing' gesture
point_history.append(landmark_list[8])
else:
point_history.append([0, 0])
# Drawing functions (simplified)
# debug_image = draw_landmarks(debug_image, landmark_list)
# debug_image = draw_info_text(debug_image, ..., spoken_text, ...)
else:
point_history.append([0, 0]) # Keep history full even when no hand is detected 
# --- Display ---
cv.imshow('Hand Gesture Recognition', debug_image) 
key = cv.waitKey(10)
if key == 27: # ESC to exit 
break
cap.release() 
cv.destroyAllWindows()
if _name_ == '_main_':
# Execute the main flow 
main_processing_loop()
