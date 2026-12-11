import streamlit as st
import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps, ImageChops

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="DigitAI | Recognition System",
    page_icon="🔢",
    layout="wide"
)

# ---------------- DARK THEME CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080d1b, #10172b);
    color: #ffffff;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #9ca9c5;
    font-size: 17px;
    margin-bottom: 30px;
}

.badge {
    text-align: center;
    color: #a78bfa;
    font-size: 13px;
    letter-spacing: 3px;
    font-weight: bold;
    margin-bottom: 12px;
}

.section-title {
    color: #c4b5fd;
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 15px;
}

div[data-testid="stFileUploader"] {
    background: #151e35;
    border: 1px dashed #7056d8;
    border-radius: 15px;
    padding: 18px;
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] span,
div[data-testid="stFileUploader"] small {
    color: #e2e8f0 !important;
}

div.stButton > button {
    width: 100%;
    height: 52px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(90deg, #7047eb, #9b5de5);
    color: white;
    font-size: 17px;
    font-weight: bold;
}

div.stButton > button:hover {
    border: 1px solid #c4b5fd;
    color: white;
}

.result-card {
    background: linear-gradient(135deg, #201a43, #182b48);
    border: 1px solid #7056d8;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}

.result-number {
    font-size: 85px;
    font-weight: 900;
    color: #c4b5fd;
}

.result-label {
    color: #a5b4fc;
    font-size: 16px;
}

.info-card {
    background: #151e35;
    border: 1px solid #283653;
    border-radius: 15px;
    padding: 20px;
}

div[data-testid="stMetric"] {
    background: #151e35;
    border: 1px solid #283653;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #a5b4fc;
}

div[data-testid="stMetricValue"] {
    color: #ffffff;
}

hr {
    border-color: #283653;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    margin-top: 50px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "handwritten_digit_model.keras"
    )

model = load_model()


# ---------------- IMAGE PREPROCESSING ----------------

def preprocess_image(image):

    # Convert to grayscale
    img = ImageOps.grayscale(image)

    # Detect background brightness
    arr = np.array(img)

    corners = [
        arr[0, 0],
        arr[0, -1],
        arr[-1, 0],
        arr[-1, -1]
    ]

    # MNIST uses white digits on black background
    if np.mean(corners) > 127:
        img = ImageOps.invert(img)

    # Find digit area
    arr = np.array(img)

    mask = arr > 30

    if np.any(mask):

        ys, xs = np.where(mask)

        left = xs.min()
        right = xs.max() + 1
        top = ys.min()
        bottom = ys.max() + 1

        img = img.crop((left, top, right, bottom))

    # Resize while maintaining aspect ratio
    img.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Create 28x28 black canvas
    canvas = Image.new("L", (28, 28), 0)

    # Center digit
    x = (28 - img.width) // 2
    y = (28 - img.height) // 2

    canvas.paste(img, (x, y))

    # Normalize
    img_array = np.array(canvas).astype("float32") / 255.0

    # Reshape
    img_array = img_array.reshape(1, 28, 28, 1)

    return img_array, canvas


# ---------------- HEADER ----------------

st.markdown(
    '<div class="badge">ARTIFICIAL INTELLIGENCE • DEEP LEARNING</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">🔢 DigitAI Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Transform handwritten numbers into intelligent predictions.</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- MAIN CONTENT ----------------

left, right = st.columns([1, 1], gap="large")

with left:

    st.markdown(
        '<div class="section-title">📤 Upload Your Image</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div style="color:#94a3b8; margin-bottom:15px;">'
        'Upload a handwritten digit from 0 to 9.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        original_image = Image.open(uploaded_file).convert("RGB")

        st.image(
            original_image,
            caption="Uploaded Handwritten Image",
            width="stretch"
        )

    else:

        st.markdown("""
        <div class="info-card" style="text-align:center; padding:60px 15px;">
            <div style="font-size:55px;">🖼️</div>
            <h3 style="color:#c4b5fd;">No Image Uploaded</h3>
            <p style="color:#94a3b8;">
            Upload your handwritten digit to begin recognition.
            </p>
        </div>
        """, unsafe_allow_html=True)


with right:

    st.markdown(
        '<div class="section-title">🧠 Recognition Result</div>',
        unsafe_allow_html=True
    )

    if uploaded_file:

        st.markdown("""
        <div class="info-card" style="text-align:center; padding:35px;">
            <div style="font-size:40px;">✨</div>
            <h3 style="color:#c4b5fd;">Ready for Prediction</h3>
            <p style="color:#94a3b8;">
            Your image is ready to be analyzed by the trained model.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        predict_button = st.button(
            "🚀  Predict Digit",
            use_container_width=True
        )

        if predict_button:

            with st.spinner("AI is analyzing your image..."):

                processed_img, preview = preprocess_image(
                    original_image
                )

                prediction = model.predict(
                    processed_img,
                    verbose=0
                )

                predicted_digit = int(np.argmax(prediction))

                confidence = float(np.max(prediction) * 100)

                probabilities = prediction[0] * 100

            st.session_state["result"] = {
                "digit": predicted_digit,
                "confidence": confidence,
                "probabilities": probabilities,
                "preview": preview
            }

    else:

        st.markdown("""
        <div class="info-card" style="text-align:center; padding:60px 15px;">
            <div style="font-size:55px;">🔍</div>
            <h3 style="color:#c4b5fd;">Awaiting Input</h3>
            <p style="color:#94a3b8;">
            Prediction results will appear here.
            </p>
        </div>
        """, unsafe_allow_html=True)


# ---------------- DISPLAY RESULTS ----------------

if uploaded_file and "result" in st.session_state:

    result = st.session_state["result"]

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Prediction Analysis</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Recognized Digit",
            result["digit"]
        )

    with col2:

        st.metric(
            "Confidence Score",
            f'{result["confidence"]:.2f}%'
        )

    with col3:

        st.metric(
            "Classes Analyzed",
            "10"
        )

    st.write("")

    result_col, chart_col = st.columns([1, 1])

    with result_col:

        st.markdown(
            '<div class="result-card">'
            '<div class="result-label">PREDICTED DIGIT</div>'
            f'<div class="result-number">{result["digit"]}</div>'
            '<div class="result-label">Recognition Successful</div>'
            '</div>',
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown(
            '<div class="section-title">🖼️ Processed Image</div>',
            unsafe_allow_html=True
        )

        st.image(
            result["preview"],
            width=180
        )

    with chart_col:

        st.markdown(
            '<div class="section-title">📈 Class Probabilities</div>',
            unsafe_allow_html=True
        )

        chart_data = {
            "Digit": [str(i) for i in range(10)],
            "Probability (%)": result["probabilities"]
        }

        st.bar_chart(
            chart_data,
            x="Digit",
            y="Probability (%)"
        )

    st.write("")

    st.markdown(
        '<div class="section-title">🏆 Top 3 Predictions</div>',
        unsafe_allow_html=True
    )

    top_indices = np.argsort(
        result["probabilities"]
    )[::-1][:3]

    top_cols = st.columns(3)

    for i, index in enumerate(top_indices):

        with top_cols[i]:

            st.metric(
                f"Rank {i + 1}",
                f"Digit {index}",
                f'{result["probabilities"][index]:.2f}%'
            )


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div class="footer">
    DigitAI Recognition System | Powered by TensorFlow & Streamlit
    <br><br>
    Handwritten Digit Classification • Deep Learning
</div>
""", unsafe_allow_html=True)