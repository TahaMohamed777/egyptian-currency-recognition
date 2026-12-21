"""Simulate wider camera captures using source photos reserved by the notebook."""

import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_recognition import predict_camera

project = Path(__file__).resolve().parent
model = keras.models.load_model(project / 'best_model.keras', compile=False)
labels = ['5 EGP', '10 EGP', '20 EGP', '50 EGP', '100 EGP', '200 EGP']
split = sys.argv[1] if len(sys.argv) > 1 else 'validation'
df = pd.read_csv(project / 'results' / f'{split}_manifest.csv')
df = df[df.source == 'Kaggle close-up photos']
rng = np.random.default_rng(42 if split == 'validation' else 53)


def simulate_camera(image, scenario):
    note = np.asarray(ImageOps.exif_transpose(image).convert('RGB').resize((400, 190)))
    width, height = 640, 480
    background_color = [[65, 72, 79], [175, 151, 123], [210, 214, 220]][scenario]
    noise = rng.normal(0, 4, (height, width, 1))
    scene = np.clip(np.array(background_color) + noise, 0, 255).astype(np.uint8)
    if scenario == 2:
        note = np.clip(note.astype(float) * .75, 0, 255).astype(np.uint8)
    center = np.float32([320, 240]) + rng.uniform(-45, 45, 2).astype(np.float32)
    extent = [260, 320, 370][scenario]
    corners = np.float32([[-extent/2, -extent/4], [extent/2, -extent/4], [extent/2, extent/4], [-extent/2, extent/4]])
    angle = np.deg2rad(rng.uniform(-25, 25))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
    corners = corners @ rotation.T + center + rng.uniform(-8, 8, (4, 2)).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [399, 0], [399, 189], [0, 189]]), corners)
    warped = cv2.warpPerspective(note, matrix, (width, height))
    mask = cv2.warpPerspective(np.ones(note.shape[:2], np.uint8) * 255, matrix, (width, height))
    scene[mask > 127] = warped[mask > 127]
    return Image.fromarray(scene)


records = []
samples = df.groupby('denomination', group_keys=False).sample(n=8, random_state=71)
for index, (_, row) in enumerate(samples.iterrows()):
    image = Image.open(project / row.path)
    frame = simulate_camera(image, index % 3)
    if index % 4 == 0:
        # Some front-facing cameras return mirrored frames.
        frame = ImageOps.mirror(frame)
    raw = np.asarray(frame.resize((128, 128)), dtype=np.float32)
    probabilities = model.predict(raw[None], verbose=0)[0]
    old = labels[int(probabilities.argmax())]
    label, confidence, accepted, _, localized = predict_camera(frame, model, labels)
    records.append({'actual': row.denomination, 'old_correct': old == row.denomination,
                    'old_confident': probabilities.max() >= .8,
                    'new_correct': label == row.denomination, 'new_accepted': accepted,
                    'localized': localized, 'confidence': confidence})
    if index % 12 == 11:
        print('Evaluated', index + 1, 'camera-like photographs', flush=True)

results = pd.DataFrame(records)
for mode, accepted in [('old', results.old_confident), ('new', results.new_accepted)]:
    correct = results[mode + '_correct']
    print(mode, 'correct', int(correct.sum()), '/', len(correct), 'accepted', int(accepted.sum()),
          'accepted correct', int((accepted & correct).sum()), flush=True)
print('Localized', int(results.localized.sum()), '/', len(results))
print(results.groupby('actual')[['old_correct','new_correct','new_accepted','localized']].sum().to_string())
results.to_csv(project / 'results' / f'camera_{split}_results.csv', index=False)
