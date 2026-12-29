
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time

# تنظیمات صفحه
st.set_page_config(
    page_title="Face Detector",
    page_icon="",
    layout="centered"
)

st.title(" Face Detector")
st.write("سیستم تشخیص چهره با استفاده از هوش مصنوعی")

# بارگذاری مدل تشخیص چهره
@st.cache_resource
def load_model():
    model_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    model = cv2.CascadeClassifier(model_path)

    if model.empty():
        raise RuntimeError("مدل تشخیص چهره بارگذاری نشد!")

    return model


# تشخیص چهره
def detect_faces(image):
    model = load_model()

    # تبدیل تصویر به خاکستری
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # بهبود کیفیت تصویر
    gray = cv2.equalizeHist(gray)

    # تشخیص چهره‌ها
    faces = model.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40)
    )

    # رسم کادر دور چهره‌ها
    result = image.copy()

    for i, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        cv2.putText(
            result,
            f"Face {i + 1}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    return result, len(faces)


# دریافت تصویر
uploaded_file = st.file_uploader(
    "تصویر خود را انتخاب کنید",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        # خواندن تصویر
        image = Image.open(uploaded_file).convert("RGB")
        image = np.array(image)

        # محدود کردن اندازه تصویر
        height, width = image.shape[:2]

        if width > 1200:
            new_height = int(height * 1200 / width)
            image = cv2.resize(
                image,
                (1200, new_height)
            )

        st.subheader("تصویر ورودی")
        st.image(image, use_container_width=True)

        # شروع پردازش
        if st.button("شروع تشخیص چهره", type="primary"):

            with st.spinner("در حال تشخیص چهره‌ها..."):

                start_time = time.time()

                result, face_count = detect_faces(image)

                process_time = time.time() - start_time

            st.subheader("نتیجه تشخیص")

            st.image(
                result,
                caption="Face Detection Result",
                use_container_width=True
            )

            st.success("پردازش تصویر انجام شد!")

            col1, col2 = st.columns(2)

            col1.metric("تعداد چهره‌ها", face_count)
            col2.metric(
                "زمان پردازش",
                f"{process_time:.2f} ثانیه"
            )

            if face_count == 0:
                st.warning("هیچ چهره‌ای در تصویر پیدا نشد.")

            # دانلود تصویر خروجی
            output_image = Image.fromarray(result)

            import io
            buffer = io.BytesIO()

            output_image.save(buffer, format="PNG")

            st.download_button(
                label="دانلود تصویر نتیجه",
                data=buffer.getvalue(),
                file_name="face_detection_result.png",
                mime="image/png"
            )

    except Exception as e:
        st.error(f"خطا در پردازش تصویر: {e}")

else:
    st.info("لطفاً ابتدا یک تصویر آپلود کنید.")
