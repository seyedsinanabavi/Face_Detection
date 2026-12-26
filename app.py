import streamlit as st
import cv2
import easyocr
import numpy as np
from PIL import Image
import time

st.set_page_config(
    page_title="تشخیص پلاک خودرو",
    page_icon="",
    layout="wide"
)

st.title(" سیستم هوشمند پلاک‌خوان خودرو")
st.write("تصویر خودرو را آپلود کنید تا پلاک آن شناسایی شود.")

@st.cache_resource
def load_reader():
    return easyocr.Reader(['en'], gpu=False)

uploaded_file = st.file_uploader(
    "تصویر خودرو را انتخاب کنید",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    img = np.array(image)

    st.image(img, caption="تصویر اصلی خودرو", use_container_width=True)

    if st.button("🔍 تشخیص پلاک"):

        with st.spinner("در حال پردازش تصویر..."):

            start = time.time()

            try:
                reader = load_reader()

                gray = cv2.cvtColor(
                    img,
                    cv2.COLOR_RGB2GRAY
                )

                gray = cv2.bilateralFilter(
                    gray, 11, 17, 17
                )

                edges = cv2.Canny(
                    gray, 30, 200
                )

                contours, _ = cv2.findContours(
                    edges,
                    cv2.RETR_TREE,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                contours = sorted(
                    contours,
                    key=cv2.contourArea,
                    reverse=True
                )[:30]

                plate = None
                plate_box = None

                for contour in contours:

                    perimeter = cv2.arcLength(
                        contour, True
                    )

                    approx = cv2.approxPolyDP(
                        contour,
                        0.02 * perimeter,
                        True
                    )

                    if len(approx) == 4:

                        x, y, w, h = cv2.boundingRect(
                            approx
                        )

                        ratio = w / float(h)

                        if 2.0 < ratio < 6.5 and w > 80:

                            plate = gray[
                                y:y+h,
                                x:x+w
                            ]

                            plate_box = (x, y, w, h)
                            break

                if plate is not None:

                    st.success("محدوده احتمالی پلاک پیدا شد!")

                    x, y, w, h = plate_box

                    result_img = img.copy()

                    cv2.rectangle(
                        result_img,
                        (x, y),
                        (x+w, y+h),
                        (0, 255, 0),
                        3
                    )

                    st.image(
                        result_img,
                        caption="پلاک شناسایی‌شده",
                        use_container_width=True
                    )

                    plate = cv2.resize(
                        plate,
                        None,
                        fx=2,
                        fy=2
                    )

                    results = reader.readtext(
                        plate,
                        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                    )

                    detected_text = " ".join(
                        [text for _, text, confidence in results
                         if confidence > 0.2]
                    )

                    if detected_text:

                        st.subheader("🔢 شماره پلاک:")
                        st.success(detected_text)

                    else:
                        st.warning(
                            "پلاک پیدا شد اما متن آن خوانده نشد."
                        )

                    st.image(
                        plate,
                        caption="تصویر برش‌خورده پلاک"
                    )

                else:
                    st.warning(
                        "پلاک پیدا نشد. یک عکس واضح‌تر امتحان کنید."
                    )

                st.info(
                    f"زمان پردازش: {time.time() - start:.2f} ثانیه"
                )

            except Exception as e:
                st.error(f"خطا در پردازش: {e}")
