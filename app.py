import threading
import time
import streamlit as st
import cv2
import numpy as np
import tempfile
import uuid
from pathlib import Path
from PIL import Image

from face_engine import FaceEngine
from face_database import FaceDatabase


# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="FaceGuard AI",
    page_icon="F",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ================= CUSTOM CSS =================

# ================= PROFESSIONAL CUSTOM CSS =================

st.markdown("""
<style>

/* Main Application */
.stApp {
    background: linear-gradient(135deg, #080d1a 0%, #101a2d 100%);
    color: #e5edf8;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0b1425;
    border-right: 1px solid #24334b;
}

[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

/* Sidebar branding */
.sidebar-brand {
    font-size: 25px;
    font-weight: 900;
    color: #60a5fa;
    letter-spacing: 1px;
}

.sidebar-tagline {
    color: #94a3b8;
    font-size: 12px;
}

/* Headings */
h1, h2, h3 {
    color: #f1f5f9 !important;
    font-weight: 750 !important;
}

.main-title {
    font-size: 36px;
    font-weight: 850;
    color: #f8fafc;
    letter-spacing: -1px;
}

.subtitle {
    font-size: 15px;
    color: #94a3b8;
    margin-top: 5px;
}

/* Metric Cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172943, #111d31);
    border: 1px solid #2a405e;
    border-radius: 15px;
    padding: 22px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.18);
}

[data-testid="stMetricLabel"] {
    color: #a7b9d1 !important;
    font-size: 13px;
}

[data-testid="stMetricValue"] {
    color: #60a5fa !important;
    font-size: 30px;
    font-weight: 800;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #2563eb, #3b82f6);
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 44px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #2563eb);
    border: 1px solid #60a5fa;
    color: white;
}

/* Inputs */
.stTextInput input,
.stSelectbox div[data-baseweb="select"],
.stNumberInput input {
    background: #142238;
    color: #f8fafc;
    border-radius: 8px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #132139;
    border: 1px dashed #3b82f6;
    border-radius: 12px;
    padding: 12px;
}

/* Tables */
[data-testid="stDataFrame"] {
    border: 1px solid #263b56;
    border-radius: 10px;
    overflow: hidden;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Images */
[data-testid="stImage"] img {
    border-radius: 12px;
}

/* Divider */
hr {
    border-color: #26364d !important;
}

/* Captions */
.stCaption {
    color: #94a3b8;
}

/* Radio navigation */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #dbeafe;
    font-weight: 550;
}

/* Footer */
.footer-text {
    text-align: center;
    color: #71839d;
    font-size: 12px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)



# ================= INITIALIZE ENGINE =================

@st.cache_resource
def initialize_engine():
    return FaceEngine(), FaceDatabase()


try:
    engine, database = initialize_engine()

except Exception as error:
    st.error(f"AI Engine initialization failed: {error}")
    st.stop()

# ================= CAMERA STREAM CLASS =================

class CameraStream:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        self.opened = False
        self.open_event = threading.Event()
        self.thread = threading.Thread(
            target=self.update, daemon=True
        )
        self.thread.start()

    def update(self):
        try:
            # Open DirectShow camera inside its own thread.
            self.cap = cv2.VideoCapture(
                self.camera_index, cv2.CAP_DSHOW
            )
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            self.opened = self.cap.isOpened()
            self.open_event.set()

            if not self.opened:
                return

            while self.running:
                success, frame = self.cap.read()

                if success and frame is not None:
                    with self.lock:
                        self.frame = frame.copy()
                else:
                    time.sleep(0.05)

        except Exception as error:
            print("Camera thread error:", error)

        finally:
            self.open_event.set()
            self.opened = False

            if self.cap is not None and self.cap.isOpened():
                self.cap.release()

    def isOpened(self):
        self.open_event.wait(timeout=5)
        return self.opened

    def get_frame(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False

        if self.thread.is_alive():
            self.thread.join(timeout=3)





# ================= LIVE WEBCAM PROCESSOR =================


# ================= HELPER FUNCTIONS =================

def load_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")

    return cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )


def recognize_image(image, threshold):

    faces = engine.detect_faces(image)
    output = image.copy()

    recognized = 0
    unknown = 0
    results = []

    for face in faces:

        x, y, w, h = face[:4].astype(int)

        embedding = engine.extract_embedding(
            image, face
        )

        name, score = database.find_match(
            embedding,
            engine,
            threshold
        )

        if name == "Unknown":
            unknown += 1
            color = (0, 80, 255)
        else:
            recognized += 1
            color = (0, 220, 120)

        label = (
            f"{name} | {score:.2f}"
            if score >= 0
            else name
        )

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        cv2.putText(
            output,
            label,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        results.append({
            "Identity": name,
            "Similarity": round(score, 3),
            "Detection Confidence": round(float(face[14]), 3)
        })

    return (
        output,
        len(faces),
        recognized,
        unknown,
        results
    )

# ================= LIVE WEBCAM FUNCTION =================

def render_live_camera():
    camera = st.session_state.get("live_camera")

    if not st.session_state.get("live_camera_active", False):
        return

    if camera is None:
        st.warning("Camera is not initialized.")
        return

    frame = camera.get_frame()

    if frame is None:
        st.warning("Waiting for camera frame...")
        return

    faces = engine.detect_faces(frame)
    output = engine.annotate_image(frame, faces)

    cv2.putText(
        output, "FACEGUARD AI - LIVE", (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
    )

    output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
    st.image(output_rgb, channels="RGB", use_container_width=True)
    st.caption(f"Faces detected: {len(faces)}")





# ================= SIDEBAR NAVIGATION =================

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">FACEGUARD AI</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sidebar-tagline">INTELLIGENT FACE RECOGNITION SYSTEM</div>',
        unsafe_allow_html=True
    )
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Face Detection",
            "Face Recognition",
            "Register Person",
            "Live Webcam",
            "Video Analysis",
            "About Project"
        ],
        key="main_navigation"
    )

    st.divider()
    st.caption("FaceGuard AI | Local Processing")


if page == "Dashboard":

    st.markdown(
        '<div class="main-title">FaceGuard AI Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered facial detection and recognition system</div>',
        unsafe_allow_html=True
    )

    st.write("")

    people = database.get_people()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Registered Identities",
        len(people)
    )

    col2.metric(
        "AI Models",
        "02"
    )

    col3.metric(
        "Engine Status",
        "ONLINE"
    )

    st.write("")

    st.subheader("System Overview")

    left, right = st.columns(2)

    with left:

        st.markdown("### Face Detection")

        st.write(
            "Detect faces in uploaded images using "
            "the YuNet deep-learning model."
        )

    with right:

        st.markdown("### Face Recognition")

        st.write(
            "Compare SFace facial embeddings with "
            "registered identities using cosine similarity."
        )

    st.subheader("Registered Identities")

    if people:

        for person in people:
            st.write(f"• {person}")

    else:

        st.info("No identities registered yet.")


# ================= FACE DETECTION =================

elif page == "Face Detection":

    st.title("Face Detection")

    st.caption(
        "Detect multiple faces in an uploaded image."
    )

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="detection"
    )

    if uploaded:

        try:

            image = load_image(uploaded)

            faces = engine.detect_faces(image)

            output = engine.annotate_image(
                image,
                faces
            )

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="Original Image",
                    use_container_width=True
                )

            with col2:

                st.image(
                    cv2.cvtColor(
                        output,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="Detected Faces",
                    use_container_width=True
                )

            st.success(
                f"Detection completed: {len(faces)} face(s) found."
            )

        except Exception as error:

            st.error(f"Image processing failed: {error}")


# ================= FACE RECOGNITION =================

elif page == "Face Recognition":

    st.title("Face Recognition")

    st.caption(
        "Identify registered faces in uploaded images."
    )

    threshold = st.slider(
        "Similarity Threshold",
        min_value=0.30,
        max_value=0.80,
        value=0.363,
        step=0.01
    )

    uploaded = st.file_uploader(
        "Upload an image for recognition",
        type=["jpg", "jpeg", "png"],
        key="recognition"
    )

    if uploaded:

        try:

            image = load_image(uploaded)

            with st.spinner("Analyzing facial features..."):

                (
                    output,
                    total,
                    known,
                    unknown,
                    results
                ) = recognize_image(
                    image,
                    threshold
                )

            st.image(
                cv2.cvtColor(
                    output,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Recognition Results",
                use_container_width=True
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Faces", total)
            c2.metric("Recognized", known)
            c3.metric("Unknown", unknown)

            if results:

                st.subheader("Analysis Details")

                st.dataframe(
                    results,
                    use_container_width=True
                )

            else:

                st.warning("No faces detected in this image.")

        except Exception as error:

            st.error(f"Recognition failed: {error}")


# ================= REGISTER PERSON =================

elif page == "Register Person":

    st.title("Register New Person")

    st.caption(
        "Add a consenting participant to the local face database."
    )

    name = st.text_input(
        "Person Name",
        placeholder="Enter person's full name"
    )

    uploaded = st.file_uploader(
        "Upload a clear face image",
        type=["jpg", "jpeg", "png"],
        key="registration"
    )

    st.warning(
        "Only register people who have explicitly consented "
        "to biometric enrollment."
    )

    if uploaded:

        try:

            image = load_image(uploaded)

            faces = engine.detect_faces(image)

            st.image(
                cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Registration Image",
                width=400
            )

            st.write(f"Faces detected: {len(faces)}")

            if len(faces) > 1:

                st.warning(
                    "Multiple faces detected. "
                    "Only the largest face will be registered."
                )

            if st.button(
                "Register Identity",
                type="primary"
            ):

                if not name.strip():

                    st.error(
                        "Please enter a person's name."
                    )

                elif len(faces) == 0:

                    st.error(
                        "No face detected. Upload another image."
                    )

                else:

                    face = max(
                        faces,
                        key=lambda item: item[2] * item[3]
                    )

                    embedding = engine.extract_embedding(
                        image,
                        face
                    )

                    added = database.add_face(
                        name,
                        embedding
                    )

                    if added:

                        st.success(
                            f"{name.strip()} registered successfully!"
                        )

                        st.rerun()

                    else:

                        st.warning(
                            "This face image is already registered "
                            "for this person."
                        )

        except Exception as error:

            st.error(
                f"Registration failed: {error}"
            )
            
# ================= LIVE WEBCAM PAGE =================
elif page == "Live Webcam":

    st.title("Webcam Face Detection")
    st.write("Capture an image using your webcam and detect faces with FaceGuard AI.")

    captured_image = st.camera_input("Open webcam and capture your image")

    if captured_image is not None:
        try:
            image = Image.open(captured_image).convert("RGB")
            image_rgb = np.array(image)
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

            faces = engine.detect_faces(image_bgr)
            output = engine.annotate_image(image_bgr, faces)
            output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

            st.image(output_rgb, caption="FaceGuard AI Detection Result",
                     use_container_width=True)

            st.success(f"Detection completed. Faces detected: {len(faces)}")

        except Exception as error:
            st.error(f"Face detection failed: {error}")

    else:
        st.info("Allow camera access in your browser, then capture an image.")

# ================= VIDEO ANALYSIS =================

elif page == "Video Analysis":

    st.title("Video Face Analysis")

    st.caption(
        "Detect and recognize faces in uploaded videos."
    )

    uploaded = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov"],
        key="video"
    )

    threshold = st.slider(
        "Recognition Threshold",
        0.30,
        0.80,
        0.363,
        0.01,
        key="video_threshold"
    )

    if uploaded and st.button(
        "Start Video Analysis",
        type="primary"
    ):

        Path("outputs").mkdir(exist_ok=True)

        input_path = None
        output_path = None
        cap = None
        writer = None

        try:

            with tempfile.NamedTemporaryFile(
                suffix=Path(uploaded.name).suffix,
                delete=False
            ) as temp_input:

                temp_input.write(
                    uploaded.getvalue()
                )

                input_path = temp_input.name

            cap = cv2.VideoCapture(input_path)

            if not cap.isOpened():

                raise ValueError(
                    "Could not open uploaded video."
                )

            fps = cap.get(cv2.CAP_PROP_FPS)

            width = int(
                cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            height = int(
                cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if width <= 0 or height <= 0 or total_frames <= 0:

                raise ValueError(
                    "Invalid or unsupported video."
                )

            if fps <= 0:
                fps = 25.0

            output_path = str(
                Path("outputs") /
                f"processed_{uuid.uuid4().hex}.mp4"
            )

            writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )

            if not writer.isOpened():

                raise ValueError(
                    "Could not initialize video writer."
                )

            progress = st.progress(0)

            status = st.empty()

            processed = 0

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                faces = engine.detect_faces(frame)

                for face in faces:

                    x, y, w, h = face[:4].astype(int)

                    embedding = engine.extract_embedding(
                        frame,
                        face
                    )

                    name, score = database.find_match(
                        embedding,
                        engine,
                        threshold
                    )

                    color = (
                        (0, 220, 120)
                        if name != "Unknown"
                        else (0, 80, 255)
                    )

                    label = (
                        f"{name} | {score:.2f}"
                        if score >= 0
                        else name
                    )

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + w, y + h),
                        color,
                        2
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

                writer.write(frame)

                processed += 1

                progress.progress(
                    min(processed / total_frames, 1.0)
                )

                status.write(
                    f"Processing frame {processed}/{total_frames}"
                )

            if processed == 0:

                raise ValueError(
                    "No video frames could be processed."
                )

            st.success(
                f"Video analysis completed: {processed} frames."
            )

        except Exception as error:

            st.error(
                f"Video processing failed: {error}"
            )

        finally:

            if cap is not None:
                cap.release()

            if writer is not None:
                writer.release()

            if input_path and Path(input_path).exists():
                Path(input_path).unlink(missing_ok=True)

        if (
            output_path
            and Path(output_path).exists()
            and Path(output_path).stat().st_size > 0
        ):

            st.subheader("Processed Video")

            st.video(output_path)

            with open(output_path, "rb") as video_file:

                st.download_button(
                    "Download Processed Video",
                    data=video_file,
                    file_name="FaceGuard_Processed.mp4",
                    mime="video/mp4"
                )


# ================= ABOUT PROJECT =================

elif page == "About Project":

    st.title("About FaceGuard AI")

    st.write("""
    FaceGuard AI is a computer vision application developed
    using pre-trained deep learning models.

    **Detection:** OpenCV YuNet

    **Recognition:** OpenCV SFace

    **Feature Matching:** Cosine Similarity

    **Frontend:** Streamlit

    **Programming Language:** Python
    """)

    st.info(
        "This is an educational AI project. Recognition results "
        "are similarity-based estimates and should not be treated "
        "as verified identity or authentication."
    )

    st.subheader("Technology Architecture")

    st.code(
        "Image / Video Input\n"
        "       |\n"
        "       v\n"
        "YuNet Face Detection\n"
        "       |\n"
        "       v\n"
        "SFace Feature Extraction\n"
        "       |\n"
        "       v\n"
        "Cosine Similarity Matching\n"
        "       |\n"
        "       v\n"
        "Recognition / Unknown Result\n"
        "       |\n"
        "       v\n"
        "Streamlit Dashboard",
        language="text"
    )


# ================= FOOTER =================

st.divider()

st.caption(
    "FaceGuard AI | Computer Vision Project | "
    "Built with Python, OpenCV and Streamlit"
)
