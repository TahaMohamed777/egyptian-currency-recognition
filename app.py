"""Accessible Egyptian banknote denomination recognition."""
import json
import base64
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

st.set_page_config(page_title='CurrencyVision | Egyptian banknote recognition', page_icon='💷', layout='wide')
st.markdown(f'<style>{(ROOT / "currencyvision.css").read_text(encoding="utf-8")}</style>', unsafe_allow_html=True)


def image_uri(filename):
    encoded = base64.b64encode((ROOT / filename).read_bytes()).decode('ascii')
    return f'data:image/png;base64,{encoded}'


st.markdown(f'''<style>:root {{
    --cv-upload-icon: url("{image_uri('currencyvision_upload.png')}");
    --cv-camera-icon: url("{image_uri('currencyvision_camera.png')}");
}}</style>''', unsafe_allow_html=True)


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
        components.html(f'''<html lang="{language_code}"><body style="margin:0;background:#073e35;color:#e5f8ed;font-family:Arial,sans-serif">
        <button id="play" style="min-height:52px;width:100%;font-size:19px;font-weight:bold;background:#39e5a8;color:#002e23;border:2px solid #72f8c7;border-radius:8px;cursor:pointer" aria-label="Play voice announcement">{'تشغيل الإعلان الصوتي' if index else 'Play voice announcement'}</button>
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


try:
    model, labels = load_model()
except (OSError, ValueError, FileNotFoundError) as error:
    st.error('The trained model is unavailable. Run the training notebook and place best_model.keras and class_labels.json next to app.py.')
    st.stop()

# Top navigation keeps the display language separate from the voice language.
with st.container(key='cv_topbar'):
    brand_col, nav_col = st.columns([3, 1], vertical_alignment='center')
    with brand_col:
        st.markdown(f'''<div class="cv-brand">
            <img src="{image_uri('currencyvision_logo.png')}" alt="" />
            <span class="cv-brand-divider" aria-hidden="true"></span>
            <span class="cv-brand-name">CurrencyVision</span>
        </div>''', unsafe_allow_html=True)
    with nav_col:
        interface = st.radio('Interface language', ['en', 'ar'], format_func=lambda value: 'English' if value == 'en' else 'العربية', horizontal=True, label_visibility='collapsed', key='ui_language')


def text(english, arabic):
    return arabic if interface == 'ar' else english


direction = 'rtl' if interface == 'ar' else 'ltr'
st.markdown(f'''<style>:root {{--cv-drop-text: "{text('Drop your image here', 'اسحب صورتك إلى هنا')}";
    --cv-file-text: "{text('JPG, PNG, WEBP up to 20 MB', 'JPG، PNG، WEBP حتى 20 ميجابايت')}";}}</style>''', unsafe_allow_html=True)
st.markdown(f'''<section class="cv-hero" dir="{direction}">
    <div class="cv-hero-copy">
        <h1>{text('Egyptian banknote recognition', 'التعرّف على العملات الورقية المصرية')}</h1>
        <p>{text('Scan a banknote and hear its value.', 'امسح ورقة نقدية ضوئيًا واستمع إلى قيمتها.')}</p>
    </div>
    <img src="{image_uri('currencyvision_hero.png')}" alt="{text('Illustrated Egyptian banknotes', 'رسم لعملات ورقية مصرية')}" />
</section>''', unsafe_allow_html=True)

scan_column, result_column = st.columns([1.35, 1], gap='medium')
image_key = None
with scan_column:
    with st.container(key='scan_panel'):
        st.markdown(f"## {text('Scan a banknote', 'امسح ورقة نقدية')}")
        source = st.radio(text('Choose an image source', 'اختر مصدر الصورة'), ['upload', 'camera'],
                          format_func=lambda value: text('Upload photo', 'رفع صورة') if value == 'upload' else text('Use camera', 'استخدام الكاميرا'),
                          horizontal=True, label_visibility='collapsed', key='source_selector')
        if source == 'upload':
            photo = st.file_uploader(text('Upload a clear image of one banknote', 'ارفع صورة واضحة لورقة نقدية واحدة'), type=['jpg', 'jpeg', 'png', 'webp'], label_visibility='collapsed')
            camera_mode = st.checkbox(text('Auto crop', 'اقتصاص تلقائي'), help=text('Try when the note is small in a wider photo.', 'جرّب هذا الخيار إذا كانت الورقة النقدية صغيرة في الصورة.'), key='upload_auto_crop')
        else:
            st.caption(text('Keep all four corners visible. Place the note flat on a contrasting surface and avoid glare.', 'اجعل الزوايا الأربع ظاهرة، وضع الورقة على سطح متباين وتجنب انعكاس الضوء.'))
            photo = st.camera_input(text('Capture a clear image of one banknote', 'التقط صورة واضحة لورقة نقدية واحدة'), label_visibility='collapsed')
            camera_mode = st.checkbox(text('Auto crop', 'اقتصاص تلقائي'), value=False, key='camera_auto_crop', help=text('Optional. Enable if the note occupies a small part of the photo.', 'اختياري. فعّله إذا كانت الورقة تشغل جزءًا صغيرًا من الصورة.'))

        if photo is not None:
            try:
                image = Image.open(photo)
                image.load()
                st.image(ImageOps.exif_transpose(image), caption=text('Selected banknote image', 'صورة الورقة النقدية المحددة'), width=280)
            except (UnidentifiedImageError, OSError, ValueError):
                st.error(text('This image could not be opened. Choose another image.', 'تعذّر فتح الصورة. اختر صورة أخرى.'))
            else:
                # Changing the input or crop setting invalidates the previous result.
                image_key = ('currencyvision', source, camera_mode, photo.getvalue())
                if st.button(text('Recognize banknote', 'التعرّف على الورقة النقدية'), type='primary', use_container_width=True):
                    with st.spinner(text('Recognizing banknote…', 'جارٍ التعرّف على الورقة النقدية…')):
                        if camera_mode:
                            label, confidence, accepted, crop, localized = predict_camera(image, model, labels)
                        else:
                            label, confidence = predict(image, model, labels)
                            accepted = confidence >= CONFIDENCE_THRESHOLD
                            crop, localized = None, False
                        st.session_state.recognition_result = (image_key, label, confidence, accepted, crop, localized)

with result_column:
    with st.container(key='result_panel'):
        st.markdown(f"## {text('Recognition result', 'نتيجة التعرّف')}")
        result = st.session_state.get('recognition_result')
        language = st.session_state.get('voice_language', 'English')
        if result and image_key is not None and result[0] == image_key:
            _, label, confidence, accepted, crop, localized = result
            with st.container(key='result_state'):
                if accepted:
                    st.markdown(f'''<div dir="{direction}" role="status" aria-live="polite">
                        <div class="cv-result-label">{text('Predicted denomination', 'الفئة المتوقعة')}</div>
                        <div class="cv-result-value">{label}</div>
                        <p class="cv-confidence">{text('Model confidence', 'ثقة النموذج')} <strong>{confidence:.1%}</strong></p>
                    </div>''', unsafe_allow_html=True)
                    st.progress(confidence)
                    speak(label, language)
                else:
                    st.warning(text('Uncertain prediction. Please capture another image.', 'النتيجة غير مؤكدة. يرجى التقاط صورة أخرى.'))
                    st.markdown(f'<p class="cv-confidence">{text("Model confidence", "ثقة النموذج")} <strong>{confidence:.1%}</strong></p>', unsafe_allow_html=True)
                    if camera_mode:
                        st.caption(text('Try a closer photo with all four edges visible.', 'جرّب صورة أقرب تظهر فيها الحواف الأربع.'))
                    speak('retry', language)
                if crop is not None:
                    caption = text('Detected and straightened banknote', 'الورقة النقدية بعد تحديدها وتصحيحها') if localized else text('Central region checked for recognition', 'المنطقة الوسطى التي تم فحصها')
                    st.image(crop, caption=caption, width=240)
            st.caption(text('A high confidence score can still be incorrect.', 'قد تكون النتيجة خاطئة حتى مع ارتفاع نسبة الثقة.'))
        else:
            st.markdown(f'''<div class="cv-ready-card" dir="{direction}" role="status">
                <img src="{image_uri('currencyvision_scan.png')}" alt="" />
                <h3>{text('Ready to scan', 'جاهز للمسح')}</h3>
                <p>{text('Upload a photo to recognize the banknote value.', 'ارفع صورة للتعرّف على قيمة الورقة النقدية.') if source == 'upload' else text('Capture a photo to recognize the banknote value.', 'التقط صورة للتعرّف على قيمة الورقة النقدية.')}</p>
            </div>''', unsafe_allow_html=True)

        with st.container(key='voice_row'):
            voice_label, voice_options = st.columns([.95, 1.2], vertical_alignment='center')
            with voice_label:
                st.markdown(f'<div class="cv-voice-label">{text("Voice language", "لغة الصوت")}</div>', unsafe_allow_html=True)
            with voice_options:
                st.radio(text('Voice language', 'لغة الصوت'), ['English', 'Arabic'],
                         format_func=lambda value: 'English' if value == 'English' else 'العربية',
                         horizontal=True, label_visibility='collapsed', key='voice_language')

chips = ''.join(f'<span class="cv-chip">{label}</span>' for label in labels)
st.markdown(f'''<footer class="cv-footer" dir="{direction}">
    <div class="cv-denominations"><strong>{text('Supported denominations:', 'الفئات المدعومة:')}</strong>{chips}</div>
    <div class="cv-disclaimer">{text('Identifies denominations only. Does not verify banknote authenticity.', 'يحدّد الفئات النقدية فقط. لا يتحقق من أصالة الأوراق النقدية.')}</div>
</footer>''', unsafe_allow_html=True)
