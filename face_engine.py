
import cv2
import numpy as np
from pathlib import Path


class FaceEngine:
    """Face detection and feature extraction using YuNet + SFace."""

    def __init__(self):
        base_dir = Path(__file__).resolve().parent

        detector_path = base_dir / "models" / "face_detection_yunet_2023mar.onnx"
        recognizer_path = base_dir / "models" / "face_recognition_sface_2021dec.onnx"

        if not detector_path.exists():
            raise FileNotFoundError(f"Detector model missing: {detector_path}")

        if not recognizer_path.exists():
            raise FileNotFoundError(f"Recognition model missing: {recognizer_path}")

        self.detector = cv2.FaceDetectorYN.create(
            str(detector_path),
            "",
            (320, 320),
            0.85,
            0.3,
            5000
        )

        self.recognizer = cv2.FaceRecognizerSF.create(
            str(recognizer_path),
            ""
        )

    def detect_faces(self, image):
        """Detect faces and return bounding boxes with facial landmarks."""

        if image is None or image.size == 0:
            raise ValueError("Invalid or empty image.")

        height, width = image.shape[:2]

        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)

        return faces if faces is not None else np.empty((0, 15), dtype=np.float32)

    def extract_embedding(self, image, face):
        """Align a detected face and extract its SFace embedding."""

        aligned_face = self.recognizer.alignCrop(image, face)
        feature = self.recognizer.feature(aligned_face)

        return feature.flatten().astype(np.float32)

    def cosine_similarity(self, embedding1, embedding2):
        """Calculate cosine similarity between two face embeddings."""

        a = np.asarray(embedding1, dtype=np.float32).flatten()
        b = np.asarray(embedding2, dtype=np.float32).flatten()

        denominator = np.linalg.norm(a) * np.linalg.norm(b)

        if denominator == 0:
            return 0.0

        return float(np.dot(a, b) / denominator)

    def annotate_image(self, image, faces):
        """Draw detection boxes and confidence scores."""

        output = image.copy()

        for face in faces:
            x, y, w, h = face[:4].astype(int)
            confidence = float(face[14])

            cv2.rectangle(
                output,
                (x, y),
                (x + w, y + h),
                (0, 220, 120),
                2
            )

            label = f"Face {confidence:.2f}"

            cv2.putText(
                output,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 220, 120),
                2
            )

        return output
