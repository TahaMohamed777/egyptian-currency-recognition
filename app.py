"""Accessible Egyptian banknote denomination recognition."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import streamlit.components.v1 as components
from tensorflow import keras
from camera_recognition import predict_camera

ROOT = Path(__file__).resolve().parent
CONFIDENCE_THRESHOLD = 0.80
ANNOUNCEMENTS = {
    '5 EGP': ('Five Egyptian pounds.', 'خمسة جنيهات مصرية'),
    '10 EGP': ('Ten Egyptian pounds.', 'عشرة جنيهات مصرية'),
    '20 EGP': ('Twenty Egyptian pounds.', 'عشرون جنيهًا مصريًا'),
    '50 EGP': ('Fifty Egyptian pounds.', 'خمسون جنيهًا مصريًا'),
    '100 EGP': ('One hundred Egyptian pounds.', 'مئة جنيه مصري'),
    '200 EGP': ('Two hundred Egyptian pounds.', 'مئتا جنيه مصري'),
    'retry': ('I am not sure. Please capture another image of one banknote.', 'لم أتمكن من تحديد الفئة. يرجى التقاط صورة أخرى لورقة نقدية واحدة.'),
}

st.set_page_config(page_title='Egyptian Currency Recognition', page_icon='💷', layout='centered')
st.markdown('''<style>
    .stButton button {min-height: 3.5rem; font-size: 1.15rem; font-weight: 700; width: 100%;}
    button:focus-visible, input:focus-visible, [tabindex]:focus-visible {outline: 3px solid #ffd54a !important; outline-offset: 3px;}
    [data-testid="stMetricValue"] {font-size: 2.5rem; font-weight: 800;}
    .stMarkdown p {font-size: 1.08rem; line-height: 1.55;}
    </style>''', unsafe_allow_html=True)


@st.cache_resource
def load_model():
    with open(ROOT / 'class_labels.json', encoding='utf-8') as file:
        labels = json.load(file)
    model = keras.models.load_model(ROOT / 'best_model.keras', compile=False)
    if set(labels) != set(ANNOUNCEMENTS) - {'retry'} or model.output_shape[-1] != len(labels):
        raise ValueError('The model and label file do not match.')
    return model, labels


def predict(image, model, labels):
    processed = ImageOps.exif_transpose(image).convert('RGB').resize((128, 128), Image.Resampling.BILINEAR)
    # Normalization is already inside the saved model.
    image_batch = np.expand_dims(np.asarray(processed, dtype=np.float32), axis=0)
    probabilities = model.predict(image_batch, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return labels[index], float(probabilities[index])


def speak(key, language):
    index = 1 if language == 'Arabic' else 0
    phrase = ANNOUNCEMENTS[key][index]
    language_code = 'ar-EG' if index else 'en-US'
    sound = ROOT / 'audio' / f'{key.split()[0]}_{"ar" if index else "en"}.mp3'
    st.write(phrase)
    if sound.exists():
        st.audio(str(sound), format='audio/mpeg', autoplay=True)
    else:
        # Browser speech synthesis requires no external service and sends no photo.
        components.html(f'''<html lang="{language_code}"><body style="margin:0;background:#111827;color:white;font-family:Arial,sans-serif">
        <button id="play" style="min-height:52px;width:100%;font-size:19px;font-weight:bold;background:#facc15;color:#111827;border:2px solid white;border-radius:8px;cursor:pointer" aria-label="Play voice announcement">{'تشغيل الإعلان الصوتي' if index else 'Play voice announcement'}</button>
        <p id="status" role="status" style="font-size:15px"></p>
        <script>
        const phrase = {json.dumps(phrase)};
        const lang = {json.dumps(language_code)};
        document.getElementById('play').onclick = () => {{
            if (!('speechSynthesis' in window)) {{
                document.getElementById('status').textContent = 'Speech unavailable in this browser.'; return;
            }}
            speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance(phrase);
            utterance.lang = lang;
            const voices = speechSynthesis.getVoices();
            const voice = voices.find(v => v.lang.toLowerCase() === lang.toLowerCase()) || voices.find(v => v.lang.startsWith(lang.split('-')[0]));
            if (voice) utterance.voice = voice;
            utterance.onerror = () => document.getElementById('status').textContent = 'Speech unavailable. The announcement is written above.';
            speechSynthesis.speak(utterance);
        }};
        </script></body></html>''', height=100)


st.title('Egyptian Currency Recognition')
st.write('Identify a 5, 10, 20, 50, 100 or 200 Egyptian pound banknote. Place one note in good light, close to the camera, with the whole note filling most of the image.')
st.info('This educational application identifies denominations. It does not verify banknote authenticity or detect counterfeit money.')

try:
    model, labels = load_model()
except (OSError, ValueError, FileNotFoundError) as error:
    st.error('The trained model is unavailable. Run the training notebook and place best_model.keras and class_labels.json next to app.py.')
    st.stop()

language = st.radio('Voice language', ['English', 'Arabic'], horizontal=True)
source = st.radio('Choose an image source', ['Upload a photo', 'Use camera'], horizontal=True)
if source == 'Upload a photo':
    photo = st.file_uploader('Upload a clear image of one banknote', type=['jpg', 'jpeg', 'png', 'webp'])
    camera_mode = st.checkbox('Automatically crop the banknote in a wider photo', key='upload_auto_crop')
else:
    st.info('For camera recognition, place one banknote flat on a contrasting surface. Move the camera closer until the note fills most of the frame, keep all four corners visible, and avoid glare or motion blur.')
    photo = st.camera_input('Capture a clear image of one banknote')
    camera_mode = st.checkbox('Automatic banknote crop (optional)', value=False, key='camera_auto_crop', help='Turn this on when the banknote occupies a small part of the photo. Leave it off for a clear close-up.')

if photo is None:
    st.write('Choose or capture a photo to begin.')
else:
    try:
        image = Image.open(photo)
        image.load()
        st.image(ImageOps.exif_transpose(image), caption='Selected banknote image', width=320)
    except (UnidentifiedImageError, OSError, ValueError):
        st.error('This image could not be opened. Please choose another image.')
        st.stop()

    # Changing the photo or input source invalidates the previous result.
    image_key = (source, camera_mode, photo.getvalue())
    if st.button('Recognize banknote', type='primary'):
        with st.spinner('Recognizing banknote…'):
            if camera_mode:
                label, confidence, accepted, crop, localized = predict_camera(image, model, labels)
            else:
                label, confidence = predict(image, model, labels)
                accepted = confidence >= CONFIDENCE_THRESHOLD
                crop, localized = None, False
            st.session_state.recognition_result = (image_key, label, confidence, accepted, crop, localized)
    result = st.session_state.get('recognition_result')
    if result and result[0] == image_key:
        _, label, confidence, accepted, crop, localized = result
        st.subheader('Recognition result')
        if crop is not None:
            caption = 'Detected and straightened banknote' if localized else 'Central region checked for recognition'
            st.image(crop, caption=caption, width=320)
        if not accepted:
            st.warning('Uncertain prediction. Please capture another image.')
            if camera_mode:
                st.write('Try placing the banknote on a plain, contrasting surface and move closer so its four edges are visible.')
            st.metric('Model confidence', f'{confidence:.1%}')
            speak('retry', language)
        else:
            st.success(f'Prediction: {label}')
            st.metric('Predicted denomination', label)
            st.metric('Model confidence', f'{confidence:.1%}')
            speak(label, language)
        st.caption('A high confidence score can still be incorrect. Use independent confirmation for important transactions.')
