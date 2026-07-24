import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import numpy as np
import os

# 페이지 설정
st.set_page_config(page_title="VIBE AI 판독기", layout="wide")

st.markdown("<h1 style='text-align: center;'>📱 VIBE AI 판독기</h1>", unsafe_allow_html=True)

# 모델 불러오기 (캐시 처리)
@st.cache_resource
def load_vibe_model():
    m_path = "keras_model.h5"
    l_path = "labels.txt"
    if not os.path.exists(m_path) or not os.path.exists(l_path):
        return None, None
    model = load_model(m_path, compile=False)
    with open(l_path, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f.readlines()]
    return model, class_names

model, class_names = load_vibe_model()

if model is None:
    st.error("모델 파일을 찾을 수 없습니다. GitHub에 .h5와 .txt 파일이 있는지 확인하세요.")
    st.stop()

# 화면 레이아웃
left, right = st.columns(2)

with left:
    st.subheader("📷 카메라 촬영")
    img_file = st.camera_input("대상을 비춰주세요")

with right:
    st.subheader("🔍 판독 결과")
    if img_file:
        image = Image.open(img_file).convert("RGB")
        size = (224, 224)
        image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
        img_array = np.asarray(image)
        normalized_img = (img_array.astype(np.float32) / 127.5) - 1
        data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
        data[0] = normalized_img

        prediction = model.predict(data)
        idx = np.argmax(prediction)
        st.write(f"### 결과: {class_names[idx]}")
        st.write(f"정확도: {prediction[0][idx]:.2%}")
    else:
        st.info("사진을 찍으면 결과가 표시됩니다.")
