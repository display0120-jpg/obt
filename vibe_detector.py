import os
# 환경 변수 설정 (Keras 버전을 강제로 2로 설정)
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import numpy as np

# 페이지 설정
st.set_page_config(page_title="VIBE AI 판독기", layout="wide")

st.markdown("<h1 style='text-align: center;'>📱 VIBE AI 판독기</h1>", unsafe_allow_html=True)

# 모델 불러오기 함수
@st.cache_resource
def load_vibe_model():
    m_path = "keras_model.h5"
    l_path = "labels.txt"
    if not os.path.exists(m_path) or not os.path.exists(l_path):
        return None, None
    
    # compile=False는 필수 (버전 차이로 인한 에러 방지)
    model = load_model(m_path, compile=False)
    
    with open(l_path, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f.readlines()]
    return model, class_names

model, class_names = load_vibe_model()

if model is None:
    st.error("파일이 없습니다. GitHub에 h5와 txt 파일이 있는지 확인하세요.")
    st.stop()

left, right = st.columns(2)

with left:
    st.subheader("📷 촬영")
    img_file = st.camera_input("카메라에 비춰주세요")

with right:
    st.subheader("🔍 결과")
    if img_file:
        image = Image.open(img_file).convert("RGB")
        size = (224, 224)
        image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
        img_array = np.asarray(image)
        # 이미지 정규화
        normalized_img = (img_array.astype(np.float32) / 127.5) - 1
        data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
        data[0] = normalized_img

        prediction = model.predict(data)
        idx = np.argmax(prediction)
        
        st.write(f"### 결과: {class_names[idx]}")
        st.write(f"확신도: {prediction[0][idx]:.2%}")
    else:
        st.info("사진을 찍으면 분석 결과가 나옵니다.")
