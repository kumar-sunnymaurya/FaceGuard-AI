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



# ================= PROFESSIONAL CUSTOM CSS =================
st.markdown("""
<style>
/* FaceGuard AI - Classic Professional Theme */

.stApp {
    background: #0b1220;
    color: #e2e8f0;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

.sidebar-brand {
    font-size: 25px;
    font-weight: 800;
    color: #60a5fa;
    letter-spacing: 1px;
}

.sidebar-tagline {
    color: #94a3b8;
    font-size: 11px;
    letter-spacing: 1px;
}

h1, h2, h3 {
    color: #f1f5f9 !important;
    font-weight: 700 !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: -0.8px;
}

.subtitle {
    font-size: 14px;
    color: #94a3b8;
    margin-top: 6px;
}

[data-testid="stMetric"] {
    background: #151f30;
    border: 1px solid #29384d;
    border-radius: 12px;
    padding: 20px;
}

[data-testid="stMetricLabel"] {
    color: #a8b6c9 !important;
    font-size: 13px;
}

[data-testid="stMetricValue"] {
    color: #60a5fa !important;
    font-size: 28px;
    font-weight: 750;
}

.dashboard-card {
    background: #151f30;
    border: 1px solid #29384d;
    border-radius: 12px;
    padding: 20px;
    min-height: 145px;
    margin-bottom: 12px;
}

.dashboard-card h3 {
    font-size: 17px;
    margin-bottom: 10px;
    color: #eaf2ff !important;
}

.dashboard-card p {
    font-size: 13px;
    color: #a8b6c9;
    line-height: 1.7;
}

.section-label {
    color: #60a5fa;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.stButton > button,
.stDownloadButton > button {
    background: #2563eb;
    color: white;
    border: 1px solid #3b82f6;
    border-radius: 8px;
    min-height: 42px;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #1d4ed8;
    color: white;
    border-color: #60a5fa;
}

.stTextInput input,
.stNumberInput input {
    background: #151f30;
    color: #f8fafc;
    border-radius: 8px;
}

[data-testid="stFileUploader"] {
    background: #151f30;
    border: 1px dashed #3b82f6;
    border-radius: 10px;
    padding: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #29384d;
    border-radius: 10px;
}

[data-testid="stAlert"] {
    border-radius: 9px;
}

[data-testid="stImage"] img {
    border-radius: 10px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #dbe4f0;
    font-weight: 550;
}

hr {
    border-color: #29384d !important;
}

.footer-text {
    text-align: center;
    color: #8493a8;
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

        self.cap = cv2.VideoCapture(
            camera_index,
            cv2.CAP_DSHOW
        )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

        if self.cap.isOpened():
            self.running = True
            self.thread = threading.Thread(
                target=self.update,
                daemon=True
            )
            self.thread.start()

    def update(self):

        while self.running:

            success, frame = self.cap.read()

            if success and frame is not None:
                with self.lock:
                    self.frame = frame.copy()
            else:
                time.sleep(0.05)

    def get_frame(self):

        with self.lock:
            if self.frame is None:
                return None

            return self.frame.copy()

    def isOpened(self):
        return self.cap.isOpened()

    def stop(self):

        self.running = False

        if self.thread is not None:
            self.thread.join(timeout=2)

        if self.cap.isOpened():
            self.cap.release()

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
@st.fragment(run_every=0.1)
def render_live_camera():

    if not st.session_state.get("live_camera_active", False):
        return

    camera = st.session_state.get("live_camera")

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
        output,
        f"Faces Detected: {len(faces)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    output_rgb = cv2.cvtColor(
        output,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        output_rgb,
        channels="RGB",
        use_container_width=True
    )

    st.caption(f"Live faces detected: {len(faces)}")

# ================= SIDEBAR =================

with st.sidebar:

    st.markdown("## FACEGUARD AI")

    st.caption("Intelligent Face Analysis Platform")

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
    ]
)

    st.divider()

    st.caption("POWERED BY")
    st.write("OpenCV â€¢ YuNet â€¢ SFace")

    st.caption("Local Processing | Privacy First")


# ================= DASHBOARD =================

if page == "Dashboard":

    people = database.get_people()

    # Dashboard Header
    st.markdown(
        '<div class="main-title">FaceGuard AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Intelligent Face Detection & Recognition Platform</div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.markdown(
        '<div class="section-label">SYSTEM OVERVIEW</div>',
        unsafe_allow_html=True
    )
    st.write("")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Registered Identities",
        len(people)
    )

    col2.metric(
        "AI Models",
        "02"
    )

    col3.metric(
        "Core Modules",
        "05"
    )

    col4.metric(
        "Engine Status",
        "ONLINE"
    )

    st.write("")
    st.divider()

    # AI Technology Section
    st.markdown("### AI Technology Stack")
    st.caption("Core computer vision components powering FaceGuard AI.")

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="dashboard-card">
            <h3>YuNet Face Detection</h3>
            <p>
                Detects and locates human faces in images and video
                using a pre-trained deep learning model.
            </p>
            <p><b>Role:</b> Face Localization</p>
            <p><b>Framework:</b> OpenCV</p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="dashboard-card">
            <h3>SFace Face Recognition</h3>
            <p>
                Extracts facial feature embeddings and supports
                similarity-based comparison with registered faces.
            </p>
            <p><b>Role:</b> Feature Extraction</p>
            <p><b>Framework:</b> OpenCV</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Application Modules
    st.markdown("### Application Modules")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="dashboard-card">
            <h3>Face Detection</h3>
            <p>Locate faces in uploaded images.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="dashboard-card">
            <h3>Face Recognition</h3>
            <p>Compare facial embeddings with registered identities.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="dashboard-card">
            <h3>Person Registration</h3>
            <p>Enroll consenting participants in the local database.</p>
        </div>
        """, unsafe_allow_html=True)

    c4, c5 = st.columns(2)

    with c4:
        st.markdown("""
        <div class="dashboard-card">
            <h3>Live Webcam</h3>
            <p>Capture webcam images and detect faces.</p>
        </div>
        """, unsafe_allow_html=True)

    with c5:
        st.markdown("""
        <div class="dashboard-card">
            <h3>Video Analysis</h3>
            <p>Process uploaded videos for face detection and recognition.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Registered Identities
    st.markdown("### Registered Identities")

    if people:
        st.success(f"{len(people)} identity record(s) available locally.")

        st.dataframe(
            [{"Person Name": person} for person in people],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No identities registered yet. Use Register Person to add a consenting participant.")

    st.write("")

    # Privacy Notice
    st.markdown("""
    <div class="dashboard-card">
        <h3>Privacy & Responsible Use</h3>
        <p>
            FaceGuard AI is an educational computer vision project.
            Facial data should only be registered with explicit consent.
            Recognition scores indicate similarity, not verified identity.
        </p>
    </div>
    """, unsafe_allow_html=True)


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

    st.title("Live Face Detection")

    st.write("Real-time face detection using OpenCV.")

    if "live_camera_active" not in st.session_state:
        st.session_state.live_camera_active = False

    if "live_camera" not in st.session_state:
        st.session_state.live_camera = None

    col1, col2 = st.columns(2)

    with col1:

        if st.button("START CAMERA", use_container_width=True):

            camera = CameraStream()

            if camera.isOpened():

                st.session_state.live_camera = camera
                st.session_state.live_camera_active = True
                st.rerun()

            else:

                camera.stop()
                st.error("Webcam not found. Check camera connection.")

    with col2:

        if st.button("STOP CAMERA", use_container_width=True):

            camera = st.session_state.live_camera

            if camera is not None:
                camera.stop()

            st.session_state.live_camera = None
            st.session_state.live_camera_active = False

            st.rerun()

    if st.session_state.live_camera_active:
        render_live_camera()
    else:
        st.info("Click START CAMERA to begin live face detection.")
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


