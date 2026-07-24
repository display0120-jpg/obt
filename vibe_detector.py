import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # 에러 로그 간소화

import streamlit as st
import numpy as np
from PIL import Image, ImageOps

# 텐서플로우를 뒤늦게 불러오기 (설치 확인용)
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
except ImportError:
    st.error("텐서플로우 설치 중입니다... 1~2분만 기다린 후 새로고침(F5) 해주세요.")
    st.stop()

st.set_page_config(page_title="VIBE AI", layout="wide")
st.title("📱 VIBE AI 판독기")

@st.cache_resource
def load_vibe_model():
    if not os.path.exists("keras_model.h5"):
        return None, None
    model = load_model("keras_model.h5", compile=False)
    with open("labels.txt", "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f.readlines()]
    return model, class_names

model, class_names = load_vibe_model()

if model is None:
    st.error("GitHub에 'keras_model.h5' 파일이 없습니다!")
    st.stop()

img_file = st.camera_input("촬영")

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
    st.success(f"결과: {class_names[idx]} ({prediction[0][idx]:.2%})")
