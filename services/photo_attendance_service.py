"""
Photo Attendance Service — mark attendance from a single class photo.
Teacher uploads one group photo → system finds all faces → marks them present.

Tuned for top-mounted CCTV cameras where faces appear tilted downward, and
for group photos of up to EXPECTED_CLASS_SIZE (default 60) students.
"""
import cv2
import numpy as np

from core.config import face_settings
from services.embedding_service import FaceEmbeddingService


class PhotoAttendanceService:
    def __init__(self):
        self.embedding_service = FaceEmbeddingService()

    def _preprocess_photo(self, img: np.ndarray, expected_faces: int = None) -> np.ndarray:
        """
        Upscale small images so RetinaFace can detect faces reliably.

        A flat 1280px floor works for a handful of people but leaves each
        face at ~15-25px in a 60-person classroom photo — well under
        MIN_FACE_SIZE. Scale the target width with the expected headcount
        instead, so a 60-student photo gets meaningfully more resolution
        per face than a 5-student one.
        """
        expected_faces = expected_faces or face_settings.EXPECTED_CLASS_SIZE
        h, w = img.shape[:2]

        # Rough heuristic: assume faces are laid out roughly in a grid, so
        # resolution-per-face scales with sqrt(expected_faces). Floor of
        # 1280 for small photos, scaling up toward ~3200px for 60 students.
        target_w = max(1280, int(320 * (expected_faces ** 0.5)))

        if w < target_w:
            scale = target_w / w
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
            print(f"   📐 Upscaled to {img.shape[1]}x{img.shape[0]} (target_w={target_w} for ~{expected_faces} faces)")
        return img

    def process_class_photo(self, image_bytes: bytes, class_id: str, session_id: str) -> dict:
        """
        Uses the SAME detect_and_embed_faces() / match_embedding_to_students()
        (and, when trained, the class's SVM) that webcam and CCTV use —
        this is what guarantees all three recognition sources agree on the
        same face instead of each running its own copy of the logic.
        """
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image")

        embeddings = self.embedding_service.get_class_embeddings(class_id)
        if not embeddings:
            raise ValueError("No students enrolled for face recognition in this class")

        # Size the upscale target off however many students are actually
        # enrolled in this class (capped by EXPECTED_CLASS_SIZE as a floor)
        # rather than always assuming the configured default.
        expected_faces = max(len(embeddings), face_settings.EXPECTED_CLASS_SIZE)
        img = self._preprocess_photo(img, expected_faces=expected_faces)

        photo_threshold = self.embedding_service.threshold + face_settings.PHOTO_THRESHOLD_DELTA

        print(f"📸 [PHOTO-UPLOAD] Processing class photo for {class_id}...")
        print(f"   Image: {img.shape[1]}x{img.shape[0]}, model={self.embedding_service.model_name}, "
              f"threshold={photo_threshold:.2f} (photo mode)")
        print(f"   Enrolled: {len(embeddings)} students")

        faces_in_photo = self.embedding_service.detect_and_embed_faces(img)
        print(f"   Faces passing quality gate: {len(faces_in_photo)}")

        from services.classifier_service import predict_with_classifier
        by_student_id = {k["student_id"]: k for k in embeddings}

        matched = []
        unmatched_count = 0

        for i, face in enumerate(faces_in_photo):
            query_emb = face["embedding"]

            best_match, best_distance, confident = None, float("inf"), False
            svm_result = predict_with_classifier(class_id, query_emb)
            if svm_result:
                pred_student_id, svm_probability = svm_result
                candidate = by_student_id.get(pred_student_id)
                if candidate and svm_probability >= face_settings.SVM_MIN_PROBABILITY:
                    cos_dist, cos_ok = self.embedding_service.match_embedding_to_specific_student(
                        query_emb, candidate, threshold=photo_threshold,
                    )
                    if cos_ok:
                        best_match, best_distance, confident = candidate, cos_dist, True

            if not confident:
                best_match, best_distance, confident = self.embedding_service.match_embedding_to_students(
                    query_emb, embeddings, threshold=photo_threshold,
                )

            print(f"   Face {i + 1}: best={best_match['student_name'] if best_match else 'None'}, "
                  f"dist={best_distance:.4f}, threshold={photo_threshold:.2f}")

            if confident:
                confidence = round((1 - best_distance) * 100, 1)
                already_matched = any(m["student_id"] == best_match["student_id"] for m in matched)
                if not already_matched:
                    matched.append({
                        "student_id": best_match["student_id"],
                        "student_name": best_match["student_name"],
                        "email": best_match["email"],
                        "confidence": confidence,
                    })
                    print(f"   ✅ Face {i + 1}: {best_match['student_name']} ({confidence}%)")
            else:
                unmatched_count += 1
                print(f"   ❌ Face {i + 1}: No confident match (distance={best_distance:.4f})")

        return {
            "total_faces_detected": len(faces_in_photo),
            "matched": matched,
            "unmatched_faces": unmatched_count,
        }
