
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
import io

# -------------------------------
# تنظیمات صفحه
# -------------------------------

st.set_page_config(
    page_title="Face Detector",
    page_icon="👤",
    layout="centered"
)

st.title("👤 Face Detector")
st.write("سیستم تشخیص چهره با استفاده از Python و OpenCV")

st.divider()


# -------------------------------
# بارگذاری مدل
# -------------------------------

@st.cache_resource
def load_model():

    model_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    model = cv2.CascadeClassifier(model_path)

    if model.empty():
        raise RuntimeError(
            "مدل تشخیص چهره بارگذاری نشد!"
        )

    return model


# -------------------------------
# تشخیص چهره
# -------------------------------

def detect_faces(image):

    model = load_model()

    # تبدیل تصویر به خاکستری
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # بهبود کنتراست
    gray = cv2.equalizeHist(gray)

    # تشخیص چهره
    faces = model.detectMultiScale(
        gray,
        scaleFactor=1.15,
        minNeighbors=8,
        minSize=(80, 80),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    # تصویر خروجی
    result = image.copy()

    # رسم کادرها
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
            (x, max(y - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    return result, len(faces)


# -------------------------------
# آپلود تصویر
# -------------------------------

uploaded_file = st.file_uploader(
    "تصویر خود را انتخاب کنید",
    type=["jpg", "jpeg", "png"]
)


# -------------------------------
# پردازش تصویر
# -------------------------------

if uploaded_file is not None:

    try:

        # محدودیت حجم فایل
        if uploaded_file.size > 10 * 1024 * 1024:
            st.error("حجم تصویر نباید بیشتر از 10 مگابایت باشد.")
            st.stop()

        # باز کردن تصویر
        image = Image.open(uploaded_file).convert("RGB")

        image = np.array(image)

        # تغییر اندازه تصویر
        height, width = image.shape[:2]

        if width > 1200:

            new_height = int(height * 1200 / width)

            image = cv2.resize(
                image,
                (1200, new_height)
            )

        st.subheader("تصویر ورودی")

        st.image(
            image,
            width="stretch"
        )

        st.divider()

        # دکمه تشخیص
        if st.button(
            "شروع تشخیص چهره",
            type="primary",
            width="stretch"
        ):

            with st.spinner("در حال بررسی تصویر..."):

                start_time = time.time()

                result, face_count = detect_faces(image)

                process_time = time.time() - start_time

            # نمایش نتیجه
            st.subheader("نتیجه تشخیص")

            st.image(
                result,
                caption="Face Detection Result",
                width="stretch"
            )

            st.success("پردازش تصویر انجام شد!")

            # نمایش اطلاعات
            col1, col2 = st.columns(2)

            col1.metric(
                "تعداد چهره‌ها",
                face_count
            )

            col2.metric(
                "زمان پردازش",
                f"{process_time:.2f} ثانیه"
            )

            if face_count == 0:

                st.warning(
                    "هیچ چهره‌ای در تصویر پیدا نشد."
                )

            else:

                st.info(
                    f"{face_count} چهره در تصویر شناسایی شد."
                )

            # دانلود تصویر
            output_image = Image.fromarray(result)

            buffer = io.BytesIO()

            output_image.save(
                buffer,
                format="PNG"
            )

            st.download_button(
                label="دانلود تصویر نتیجه",
                data=buffer.getvalue(),
                file_name="face_detection_result.png",
                mime="image/png",
                width="stretch"
            )

    except Exception as e:

        st.error(
            f"خطا در پردازش تصویر: {e}"
        )

else:

    st.info(
        "لطفاً ابتدا یک تصویر آپلود کنید."
    )


# -------------------------------
# اطلاعات پروژه
# -------------------------------

st.divider()

st.caption(
    "FaceDetector | Python + OpenCV + Streamlit"
)

st.caption(
    "پردازش تصویر با CPU انجام می‌شود."
)
