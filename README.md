# Mouna
# This is my first Git Repository
import cv2 as cv
import numpy as np
import mediapipe as mp
import copy
import csv
import itertools
import os
from gtts import gTTS
import pyttsx3
from playsound import playsound
from collections import deque

# -------------------- CONFIGURATION --------------------

selected_language = "english"
history_length = 16

TRANSLATIONS = {
    "english": {"hello": "hello", "peace": "peace", "ok": "ok"},
    "kannada": {"hello": "ನಮಸ್ಕಾರ", "peace": "ಶಾಂತಿ", "ok": "ಸರಿ"},
    "hindi": {"hello": "नमस्ते", "peace": "शांति", "ok": "ठीक है"},
    "bhojpuri": {"hello": "प्रणाम", "peace": "शांति", "ok": "ठीक बा"}
}

GTTS_LANG_MAP = {
    "kannada": "kn",
    "hindi": "hi",
    "bhojpuri": "hi"
}

# -------------------- UTILITY FUNCTIONS --------------------

def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []

    for landmark in landmarks.landmark:
        x = min(int(landmark.x * image_width), image_width - 1)
        y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([x, y])

    return landmark_point


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)
    base_x, base_y = temp_landmark_list[0]

    for point in temp_landmark_list:
        point[0] -= base_x
        point[1] -= base_y

    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))
    max_value = max(map(abs, temp_landmark_list))

    if max_value != 0:
        temp_landmark_list = [n / max_value for n in temp_landmark_list]

    return temp_landmark_list


def speak(text):
    translated = TRANSLATIONS.get(selected_language, {}).get(text.lower(), text)
    print(f"[SPEAKING] {translated}")

    if selected_language in GTTS_LANG_MAP:
        try:
            tts = gTTS(text=translated, lang=GTTS_LANG_MAP[selected_language])
            file_path = "temp.mp3"
            tts.save(file_path)
            playsound(file_path)
            os.remove(file_path)
            return
        except Exception as e:
            print("gTTS failed:", e)

    try:
        engine = pyttsx3.init()
        engine.say(translated)
        engine.runAndWait()
    except Exception as e:
        print("pyttsx3 failed:", e)

# -------------------- MODEL PLACEHOLDERS --------------------
# Replace with your actual TFLite inference code

class KeyPointClassifier:
    def __init__(self):
        pass

    def __call__(self, landmark_list):
        return 0  # Always predicts "hello" for demo


# -------------------- MAIN LOOP --------------------

def main():
    cap = cv.VideoCapture(0)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 540)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )

    keypoint_classifier = KeyPointClassifier()

    # Label file
    labels = ["hello", "peace", "ok"]

    point_history = deque(maxlen=history_length)
    last_spoken = ""
    stable_counter = 0

    while True:
        ret, image = cap.read()
        if not ret:
            break

        image = cv.flip(image, 1)
        debug_image = copy.deepcopy(image)

        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                pre_processed = pre_process_landmark(landmark_list)

                sign_id = keypoint_classifier(pre_processed)
                spoken_text = labels[sign_id]

                if spoken_text == last_spoken:
                    stable_counter += 1
                else:
                    stable_counter = 0
                    last_spoken = spoken_text

                if stable_counter == 15:
                    speak(spoken_text)
                    stable_counter = 0

        cv.imshow("ASL Recognition", debug_image)

        if cv.waitKey(10) & 0xFF == 27:
            break

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()

