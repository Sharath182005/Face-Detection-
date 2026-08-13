import base64
import os
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import cv2
import numpy as np

import db
from core.config import face_settings
from services.liveness_service import liveness_detector

try:
    from deepface import DeepFace
except Exception as _deepface_import_error:
    DeepFace = None
    print(f"⚠️ DeepFace import failed at startup: {_deepface_import_error}")


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def _augment_image(img: np.ndarray) -> List[np.ndarray]:
    """
    Return original + up to 11 augmented variants (12 total, configurable via
    AUGMENTATION_VARIANTS) for robust multi-embedding enrollment from a
    single captured/uploaded photo. Includes downward-tilt variants for
    top-mounted CCTV cameras.
    """
    augmented = [img]
    h, w = img.shape[:2]

    # 1. CLAHE
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.merge([clahe.apply(l), a, b])
    augmented.append(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))

    # 2. Brighter
    augmented.append(cv2.convertScaleAbs(img, alpha=1.0, beta=30))

    # 3. Darker
    augmented.append(cv2.convertScaleAbs(img, alpha=1.0, beta=-30))

    # 4. Horizontal flip
    augmented.append(cv2.flip(img, 1))

    # 5. Left rotation +5
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 5, 1.0)
    augmented.append(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE))

    # 6. Right rotation -5
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -5, 1.0)
    augmented.append(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE))

    # 7. Slight blur
    augmented.append(cv2.GaussianBlur(img, (3, 3), 0))

    # 8. Mild downward tilt ~15deg (top-mounted CCTV)
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    shift = int(w * 0.08)
    dst_mild = np.float32([[shift, 0], [w - shift, 0], [w, h], [0, h]])
    M_mild = cv2.getPerspectiveTransform(src_pts, dst_mild)
    augmented.append(cv2.warpPerspective(img, M_mild, (w, h), borderMode=cv2.BORDER_REPLICATE))

    # 9. Moderate downward tilt ~25deg
    shift2 = int(w * 0.15)
    dst_mod = np.float32([[shift2, 0], [w - shift2, 0], [w, h], [0, h]])
    M_mod = cv2.getPerspectiveTransform(src_pts, dst_mod)
    augmented.append(cv2.warpPerspective(img, M_mod, (w, h), borderMode=cv2.BORDER_REPLICATE))

    # 10. Mild tilt + flip
    augmented.append(cv2.flip(
        cv2.warpPerspective(img, M_mild, (w, h), borderMode=cv2.BORDER_REPLICATE), 1
    ))

    # 11. Scale down 85% (student farther from camera)
    scale = 0.85
    rsz = cv2.resize(img, (int(w * scale), int(h * scale)))
    px = (w - rsz.shape[1]) // 2
    py = (h - rsz.shape[0]) // 2
    padded = cv2.copyMakeBorder(rsz, py, h - rsz.shape[0] - py,
                                 px, w - rsz.shape[1] - px, cv2.BORDER_REPLICATE)
    augmented.append(padded)

    # Enrollment already uses multiple real photos. Avoid running the expensive
    # FaceNet512 model on many synthetic copies of every photo.
    # Override with FACE_ENROLL_AUGMENTATIONS if extra variants are desired.
    try:
        max_variants = int(os.getenv("FACE_ENROLL_AUGMENTATIONS", "1"))
    except ValueError:
        max_variants = 1
    max_variants = max(1, min(max_variants, len(augmented)))
    return augmented[:max_variants]


# ---------------------------------------------------------------------------
# Quality-gate helpers (shared by enrollment + every recognition source)
# ---------------------------------------------------------------------------

def _facial_area_is_valid(facial_area: dict, frame_shape: tuple) -> Tuple[bool, str]:
    """
    Rejects the two failure modes that cause 'whole frame recognized as a
    face' and 'tiny noise detected as a face':
      - box covers most of the frame  → detector silently fell back to the
        full image instead of raising
      - box smaller than MIN_FACE_SIZE → too small to embed reliably
    """
    fh, fw = frame_shape[:2]
    w = facial_area.get("w", 0)
    h = facial_area.get("h", 0)

    if w <= 0 or h <= 0:
        return False, "zero_size"

    if w < face_settings.MIN_FACE_SIZE or h < face_settings.MIN_FACE_SIZE:
        return False, f"too_small ({w}x{h}px)"

    frame_area = max(fw * fh, 1)
    face_area_ratio = (w * h) / frame_area
    if face_area_ratio > face_settings.MAX_FACE_AREA_RATIO:
        return False, f"whole_frame_fallback ({face_area_ratio:.0%} of frame)"

    return True, "ok"


def _is_too_blurry(gray_roi: np.ndarray) -> bool:
    if gray_roi is None or gray_roi.size == 0:
        return True
    return cv2.Laplacian(gray_roi, cv2.CV_64F).var() < face_settings.MIN_BLUR_VARIANCE


def _crop_from_facial_area(frame: np.ndarray, facial_area: dict) -> Optional[np.ndarray]:
    fh, fw = frame.shape[:2]
    x = max(0, facial_area.get("x", 0))
    y = max(0, facial_area.get("y", 0))
    x2 = min(fw, x + facial_area.get("w", 0))
    y2 = min(fh, y + facial_area.get("h", 0))
    if x2 <= x or y2 <= y:
        return None
    return frame[y:y2, x:x2]


def _extract_embedding(img: np.ndarray, model_name: str, detector: str) -> Optional[np.ndarray]:
    """
    Enrollment-time embedding extraction. Enrollment photos are curated,
    single-face, teacher-supplied images, so a controlled fallback to
    enforce_detection=False is acceptable here — but the returned box is
    still validated against a whole-frame fallback before being trusted.
    """
    if DeepFace is None:
        return None
    chain = [detector]
    if detector not in ("mtcnn", "opencv"):
        chain += ["mtcnn", "opencv"]
    elif detector != "opencv":
        chain += ["opencv"]

    for det in chain:
        try:
            result = DeepFace.represent(
                img_path=img, model_name=model_name,
                detector_backend=det, enforce_detection=True,
            )
            if result:
                facial_area = result[0].get("facial_area", {})
                ok, _ = _facial_area_is_valid(facial_area, img.shape)
                if ok:
                    return np.array(result[0]["embedding"])
        except Exception:
            pass

    for det in chain:
        try:
            result = DeepFace.represent(
                img_path=img, model_name=model_name,
                detector_backend=det, enforce_detection=False,
            )
            if result:
                facial_area = result[0].get("facial_area", {})
                ok, _ = _facial_area_is_valid(facial_area, img.shape)
                if ok:
                    return np.array(result[0]["embedding"])
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class FaceEmbeddingService:
    """
    Pipeline implemented here:

        student photo → 12 augmented variants → FaceNet512 → 512-D
        embeddings (stored in MySQL) → SVM classifier trained on top
        (classifier_service.py) → recognition = SVM prediction, cross-
        checked against cosine similarity + margin before being trusted.

    This class owns embedding extraction, storage, and the cosine-distance
    matcher (used as the verification step and as the fallback when a
    class doesn't have a trained classifier yet). SVM training/
    prediction lives in services/classifier_service.py.
    """

    _model_warmed = False

    def __init__(self):
        self.model_name = face_settings.FACE_MODEL
        self.detector = face_settings.FACE_DETECTOR
        self.threshold = face_settings.FACE_DISTANCE_THRESHOLD
        self.margin = face_settings.MATCH_MARGIN
        self.top_k = face_settings.MATCH_TOP_K_EMBEDDINGS

        # Warm the expensive FaceNet model once per Python process.
        self._warm_model_once()

    def _warm_model_once(self):
        if FaceEmbeddingService._model_warmed or DeepFace is None:
            return

        try:
            print(f"🔥 Warming {self.model_name} once at backend startup...")
            DeepFace.build_model(self.model_name)
            FaceEmbeddingService._model_warmed = True
            print("✅ Face model warmed and ready.")
        except Exception as exc:
            print(f"⚠️ Face model warm-up failed: {exc}")
            print("   The first enrollment/recognition request will initialize it lazily.")

    # ── Enroll ──────────────────────────────────────────────────────────────

    def _check_similar_to_others(self, student_id: str, new_embeddings: List[List[float]]) -> Optional[dict]:
        """
        Compares the newly captured embeddings against every OTHER student
        already enrolled in the SAME class (cross-class similarity doesn't
        matter — recognition only ever compares within one class).

        Uses the SAME top-K mean-distance scoring as real recognition
        (match_embedding_to_students), not a raw minimum over every
        pairwise comparison. With up to MAX_ENROLLMENT_IMAGES x
        AUGMENTATION_VARIANTS_PER_PHOTO embeddings per student on both
        sides (e.g. 48), a raw minimum over thousands of pairwise
        comparisons trends lower purely from volume — by chance, at least
        one of thousands of noisy comparisons dips below threshold even
        between two genuinely different people. Averaging each new
        embedding's top-K closest distances to a candidate student (then
        averaging across all new embeddings) only flags a real look-alike
        risk — the same signal real recognition would actually produce.

        Returns None if no one in the class scores that close, else
        {"student_id", "distance"} for the closest look-alike.
        """
        student = db.fetch_one("SELECT class_id FROM students WHERE student_id = %s", (student_id,))
        if not student:
            return None
        class_id = student["class_id"]

        others = db.fetch_all(
            """
            SELECT fe.student_id, fe.embeddings
            FROM face_embeddings fe
            JOIN students s ON s.student_id = fe.student_id
            WHERE s.class_id = %s AND fe.student_id != %s
            """,
            (class_id, student_id),
        )
        if not others:
            return None

        new_arrs = [np.array(e) for e in new_embeddings]

        closest_id, closest_score = None, None
        for row in others:
            try:
                stored = [np.array(e) for e in db.from_json(row["embeddings"])]
            except Exception:
                continue
            if not stored:
                continue

            per_embedding_scores = []
            for ne in new_arrs:
                dists = sorted(self._cosine_distance(ne, se) for se in stored)
                top_k = dists[: self.top_k]
                per_embedding_scores.append(sum(top_k) / len(top_k))

            student_score = sum(per_embedding_scores) / len(per_embedding_scores)
            if closest_score is None or student_score < closest_score:
                closest_score = student_score
                closest_id = row["student_id"]

        if closest_id is not None and closest_score < self.threshold:
            return {"student_id": closest_id, "distance": round(float(closest_score), 4)}
        return None

    def enroll_student(self, student_id: str, image_bytes_list: List[bytes]) -> dict:
        """
        Enrolls a student from MIN_ENROLLMENT_IMAGES-MAX_ENROLLMENT_IMAGES
        real photos (default 4-10). Real photos captured in genuinely
        different conditions (glasses on/off, different lighting, slight
        angle, with or without a beard) give the classifier real appearance
        variation to average over — something synthetic augmentation alone
        can't provide. Each accepted real photo is ALSO expanded into
        AUGMENTATION_VARIANTS_PER_PHOTO synthetic variants for extra
        robustness to camera/lighting conditions, so total embeddings
        stored = num_valid_photos x AUGMENTATION_VARIANTS_PER_PHOTO.
        The min/max photo limits apply to real photos, not to the
        synthetic variants generated from them.
        """
        min_n = face_settings.MIN_ENROLLMENT_IMAGES
        max_n = face_settings.MAX_ENROLLMENT_IMAGES

        if len(image_bytes_list) > max_n:
            raise ValueError(
                f"Too many photos: got {len(image_bytes_list)}, maximum is {max_n}."
            )

        print(f"🔍 Enrolling {student_id} from {len(image_bytes_list)} real photo(s)...")

        embeddings: List[List[float]] = []
        valid_photo_count = 0
        for idx, image_bytes in enumerate(image_bytes_list):
            np_arr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                print(f"  photo {idx + 1}/{len(image_bytes_list)} ❌ could not decode")
                continue

            variants = _augment_image(img)
            photo_embeddings = []
            for v_idx, variant in enumerate(variants):
                print(
                    f"    embedding photo {idx + 1}/{len(image_bytes_list)} "
                    f"variant {v_idx + 1}/{len(variants)}..."
                )
                emb = _extract_embedding(variant, self.model_name, self.detector)
                if emb is not None:
                    photo_embeddings.append(emb.tolist())

            if photo_embeddings:
                embeddings.extend(photo_embeddings)
                valid_photo_count += 1
                print(
                    f"  photo {idx + 1}/{len(image_bytes_list)} ✅ "
                    f"{len(photo_embeddings)}/{len(variants)} variant(s) embedded"
                )
            else:
                print(f"  photo {idx + 1}/{len(image_bytes_list)} ❌ no face detected in any variant — skipped")

        if valid_photo_count < min_n:
            raise ValueError(
                f"Only {valid_photo_count} of {len(image_bytes_list)} photo(s) had a usable face "
                f"— need at least {min_n} valid photos. Use clear, front-facing, well-lit photos, "
                f"and try uploading a few more (e.g. with/without glasses, slightly different angle)."
            )

        print(
            f"  ✅ {valid_photo_count} valid photo(s) → {len(embeddings)} total embeddings for {student_id}"
        )

        similar = self._check_similar_to_others(student_id, embeddings)
        if similar:
            print(
                f"  ⚠️  ALERT: {student_id}'s face is too similar to already-enrolled "
                f"{similar['student_id']} (distance={similar['distance']}, "
                f"threshold={self.threshold}) — BLOCKING enrollment to avoid recognition confusion."
            )
            return {
                "student_id": student_id,
                "enrolled": False,
                "blocked": True,
                "similar_to": similar,
                "warning": (
                    f"Enrollment blocked: this face is too similar to already-enrolled "
                    f"student {similar['student_id']} (distance={similar['distance']}, "
                    f"threshold={self.threshold}). Recognition would likely confuse these "
                    f"two people. Use clearer/different photos, or verify this isn't a "
                    f"duplicate enrollment of the same person under a different ID."
                ),
            }

        db.execute(
            """
            INSERT INTO face_embeddings
                (student_id, embeddings, embedding, model, num_embeddings, enrolled_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                embeddings        = VALUES(embeddings),
                embedding         = VALUES(embedding),
                model             = VALUES(model),
                num_embeddings    = VALUES(num_embeddings),
                updated_at        = NOW()
            """,
            (
                student_id,
                db.to_json(embeddings),
                db.to_json(embeddings[0]),
                self.model_name,
                len(embeddings),
                datetime.now(timezone.utc).replace(tzinfo=None),
            ),
        )

        return {"student_id": student_id, "enrolled": True, "embeddings_stored": len(embeddings)}

    # ── Load enrolled embeddings for a class ────────────────────────────

    def get_class_embeddings(self, class_id: str) -> List[dict]:
        """
        Returns [{student_id, student_name, email, embeddings:[np.array,...]}]
        for every enrolled student in the class. Used both by the cosine
        matcher directly and by classifier_service.py to build SVM training data.
        """
        students = db.fetch_all(
            "SELECT student_id, student_name, email FROM students WHERE class_id = %s",
            (class_id,),
        )
        print(f"📋 {len(students)} students in {class_id}")
        if not students:
            return []

        student_ids = [s["student_id"] for s in students]
        placeholders = ",".join(["%s"] * len(student_ids))
        rows = db.fetch_all(
            f"SELECT student_id, embeddings, embedding FROM face_embeddings "
            f"WHERE student_id IN ({placeholders})",
            tuple(student_ids),
        )
        emb_by_student = {r["student_id"]: r for r in rows}

        expected_dim = 512 if "512" in self.model_name else 128
        embeddings = []
        for s in students:
            row = emb_by_student.get(s["student_id"])
            if not row:
                continue
            raw_embs = db.from_json(row.get("embeddings")) or [db.from_json(row.get("embedding"))]
            emb_arrays = [np.array(e) for e in raw_embs if e is not None]
            emb_arrays = [e for e in emb_arrays if len(e) == expected_dim]

            if not emb_arrays:
                print(f"  ⚠️  {s['student_name']} has no valid {expected_dim}-dim embeddings — re-enroll")
                continue

            embeddings.append({
                "student_id": s["student_id"],
                "student_name": s.get("student_name", "Unknown"),
                "email": s.get("email", ""),
                "embeddings": emb_arrays,
            })

        print(f"🧠 {len(embeddings)} students with valid embeddings loaded")
        return embeddings

    # ── CCTV / low-quality frame preprocessing ──────────────────────────────

    def preprocess_cctv_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess top-down/angled CCTV frame before face detection.
        - Upscales so small faces are detectable
        - CLAHE contrast for class window glare
        - Mild sharpening for RTSP compression blur
        """
        h, w = frame.shape[:2]
        scale = max(1.0, 1920 / max(h, w))
        if scale > 1.0:
            new_w, new_h = int(w * scale), int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            print(f"   📐 Upscaled {w}x{h} → {new_w}x{new_h}")

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        frame = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

        kernel = np.array([[0, -0.5, 0],
                            [-0.5, 3, -0.5],
                            [0, -0.5, 0]])
        frame = cv2.filter2D(frame, -1, kernel)
        return frame

    # ── Shared detect + embed (used identically by webcam, CCTV, photo) ─────

    def detect_and_embed_faces(self, frame: np.ndarray, detector: str = None) -> List[dict]:
        """
        Detect faces, apply the quality gate, and remove duplicate/overlapping
        detections of the same physical face.

        RetinaFace can occasionally return two boxes for one face. Without
        deduplication, the first box may match the enrolled student while the
        second box may be treated as an "unknown" face. This method removes
        overlapping/nested duplicate boxes before recognition.
        """
        if DeepFace is None:
            print("⚠️ DeepFace is unavailable — cannot detect faces")
            return []

        detector = detector or self.detector
        chain = [detector]
        if detector not in ("mtcnn", "opencv"):
            chain += ["mtcnn", "opencv"]
        elif detector != "opencv":
            chain += ["opencv"]

        faces, used_detector = [], None

        # Use the configured detector first. Only fall back when it returns
        # nothing, so results from multiple detectors are not combined.
        for enforce in (True, False):
            for det in chain:
                try:
                    faces = DeepFace.represent(
                        img_path=frame,
                        model_name=self.model_name,
                        detector_backend=det,
                        enforce_detection=enforce,
                    )
                    if faces:
                        used_detector = det
                        break
                except Exception:
                    continue
            if faces:
                break

        if not faces:
            print("👁️  0 face(s) detected")
            return []

        # ---------------------------------------------------------------
        # Quality gate
        # ---------------------------------------------------------------
        valid = []

        for face_data in faces:
            facial_area = face_data.get("facial_area", {})
            ok, reason = _facial_area_is_valid(facial_area, frame.shape)

            if not ok:
                print(f"  ⏭️  Rejected detection ({reason})")
                continue

            confidence = face_data.get("face_confidence")
            if confidence is not None and confidence < face_settings.MIN_DETECTION_CONFIDENCE:
                print(f"  ⏭️  Rejected low-confidence detection ({confidence:.2f})")
                continue

            roi = _crop_from_facial_area(frame, facial_area)
            if roi is not None and roi.size > 0:
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
                if _is_too_blurry(gray):
                    print("  ⏭️  Rejected blurry detection")
                    continue

            valid.append({
                "embedding": np.array(face_data["embedding"]),
                "facial_area": facial_area,
                "confidence": confidence,
            })

        if not valid:
            print(f"👁️  0/{len(faces)} face(s) passed quality gate (detector={used_detector})")
            return []

        # ---------------------------------------------------------------
        # Duplicate suppression / NMS
        # ---------------------------------------------------------------
        def box_metrics(box):
            x = float(box.get("x", 0))
            y = float(box.get("y", 0))
            w = max(0.0, float(box.get("w", 0)))
            h = max(0.0, float(box.get("h", 0)))
            return x, y, w, h, w * h

        def overlap_metrics(a, b):
            ax, ay, aw, ah, area_a = box_metrics(a)
            bx, by, bw, bh, area_b = box_metrics(b)

            ax2, ay2 = ax + aw, ay + ah
            bx2, by2 = bx + bw, by + bh

            iw = max(0.0, min(ax2, bx2) - max(ax, bx))
            ih = max(0.0, min(ay2, by2) - max(ay, by))
            intersection = iw * ih

            union = area_a + area_b - intersection
            iou = intersection / union if union > 0 else 0.0
            smaller_area = min(area_a, area_b)
            contained_ratio = intersection / smaller_area if smaller_area > 0 else 0.0
            return iou, contained_ratio

        def quality_score(item):
            box = item["facial_area"]
            _, _, _, _, area = box_metrics(box)
            confidence = item.get("confidence")
            confidence_score = float(confidence) if confidence is not None else 0.0
            return confidence_score, area

        # Best-quality detections are kept first. If two boxes overlap heavily,
        # retain the better one and discard the duplicate.
        valid.sort(key=quality_score, reverse=True)
        deduplicated = []

        for candidate in valid:
            duplicate = False
            for existing in deduplicated:
                iou, contained_ratio = overlap_metrics(
                    candidate["facial_area"],
                    existing["facial_area"],
                )

                # Either substantial IoU or one box being mostly contained
                # inside another is enough to identify a duplicate detection.
                if iou >= 0.35 or contained_ratio >= 0.60:
                    duplicate = True
                    print(
                        f"  🔁 Duplicate face detection removed "
                        f"(IoU={iou:.2f}, contained={contained_ratio:.2f})"
                    )
                    break

            if not duplicate:
                deduplicated.append(candidate)

        print(
            f"👁️  {len(deduplicated)}/{len(faces)} face(s) passed quality gate "
            f"after duplicate removal (detector={used_detector})"
        )
        return deduplicated

    # ── Cosine matcher (verification step + fallback matcher) ──────────────

    def match_embedding_to_students(
        self,
        query_emb: np.ndarray,
        known_embeddings: List[dict],
        threshold: float = None,
        margin: float = None,
    ) -> Tuple[Optional[dict], float, bool]:
        """
        Returns (best_match_or_None, best_distance, is_confident_match).

        Scores each student by the mean of their top-K closest stored
        (augmented) embeddings, and only accepts a match if it clears
        `threshold` AND beats the runner-up student by at least `margin`.
        """
        threshold = self.threshold if threshold is None else threshold
        margin = self.margin if margin is None else margin

        scored = []
        for known in known_embeddings:
            dists = [
                self._cosine_distance(query_emb, stored_emb)
                for stored_emb in known["embeddings"]
                if len(stored_emb) == len(query_emb)
            ]
            if not dists:
                continue
            dists.sort()
            top_k = dists[: self.top_k]
            scored.append((sum(top_k) / len(top_k), known))

        if not scored:
            return None, float("inf"), False

        scored.sort(key=lambda t: t[0])
        best_distance, best_match = scored[0]

        if best_distance > threshold:
            return None, best_distance, False

        if len(scored) > 1:
            second_distance = scored[1][0]
            if (second_distance - best_distance) < margin:
                print(
                    f"  ⚠️  Ambiguous: {best_match['student_name']} ({best_distance:.4f}) "
                    f"vs runner-up ({second_distance:.4f}) — margin too small, rejecting"
                )
                return None, best_distance, False

        return best_match, best_distance, True

    def match_embedding_to_specific_student(
        self, query_emb: np.ndarray, known: dict, threshold: float = None,
    ) -> Tuple[float, bool]:
        """Cosine distance between query_emb and one specific student's stored
        embeddings — used to verify an SVM prediction (does the top SVM
        class actually look like this face too?)."""
        threshold = self.threshold if threshold is None else threshold
        dists = [
            self._cosine_distance(query_emb, stored_emb)
            for stored_emb in known["embeddings"]
            if len(stored_emb) == len(query_emb)
        ]
        if not dists:
            return float("inf"), False
        dists.sort()
        top_k = dists[: self.top_k]
        mean_dist = sum(top_k) / len(top_k)
        return mean_dist, mean_dist <= threshold

    # ── Recognise ─────────────────────────────────────────────────────────

    def recognize_face_in_frame(
        self,
        frame: np.ndarray,
        known_embeddings: List[dict],
        class_id: str = None,
        check_liveness: bool = True,
        is_cctv: bool = False,
    ) -> Tuple[List[Tuple[str, str, str, float, bool]], int]:
        """
        Returns (matches, unmatched_count).
          matches: list of (student_id, student_name, email, confidence, is_live)
          unmatched_count: faces that passed the quality gate and liveness
            check but didn't confidently match any enrolled student — i.e.
            a real face was detected that isn't enrolled in this class.

        Recognition strategy per face:
          1. If a trained SVM classifier exists for `class_id`, use it to
             predict the most likely student + probability.
          2. Cross-check that prediction against cosine similarity to that
             specific student's stored embeddings (must also clear the
             cosine threshold) — the SVM never has final say alone.
          3. If no classifier exists yet (e.g. <2 enrolled students), fall
             back to pure cosine-similarity matching against all known
             embeddings.
        """
        if not known_embeddings:
            print("⚠️  No embeddings — cannot recognise")
            return [], 0

        if is_cctv:
            frame = self.preprocess_cctv_frame(frame)

        detector = "retinaface" if is_cctv else self.detector
        threshold = self.threshold + (face_settings.CCTV_THRESHOLD_DELTA if is_cctv else 0.0)

        faces = self.detect_and_embed_faces(frame, detector=detector)

        # Lazy import avoids a circular import (classifier_service uses this module too)
        from services.classifier_service import predict_with_classifier

        by_student_id = {k["student_id"]: k for k in known_embeddings}

        results = []
        unmatched_count = 0
        for face in faces:
            query_emb = face["embedding"]
            facial_area = face["facial_area"]

            is_live = True
            if check_liveness:
                if is_cctv:
                    is_live, liveness_reason, _ = liveness_detector.check_liveness_cctv(frame, facial_area)
                else:
                    is_live, liveness_reason, _ = liveness_detector.check_liveness(frame, facial_area)
                if not is_live:
                    print(f"  🚫 LIVENESS FAILED: {liveness_reason} — skipping")
                    continue

            best_match, best_distance, confident = None, float("inf"), False

            svm_result = predict_with_classifier(class_id, query_emb) if class_id else None
            if svm_result:
                pred_student_id, svm_probability = svm_result
                candidate = by_student_id.get(pred_student_id)
                if candidate and svm_probability >= face_settings.SVM_MIN_PROBABILITY:
                    cos_dist, cos_ok = self.match_embedding_to_specific_student(
                        query_emb, candidate, threshold=threshold,
                    )
                    if cos_ok:
                        best_match, best_distance, confident = candidate, cos_dist, True
                        print(
                            f"  🤖 SVM+cosine agree: {candidate['student_name']} "
                            f"(svm_p={svm_probability:.2f}, cos_dist={cos_dist:.4f})"
                        )
                    else:
                        print(
                            f"  ⚠️  SVM said {candidate['student_name']} (p={svm_probability:.2f}) "
                            f"but cosine distance {cos_dist:.4f} > threshold — rejecting"
                        )
                else:
                    print(f"  ❌ SVM confidence too low or unknown class (p={svm_probability:.2f})")

            if not confident:
                # Fall back to (or double-check with) pure cosine matching
                best_match, best_distance, confident = self.match_embedding_to_students(
                    query_emb, known_embeddings, threshold=threshold,
                )

            if confident:
                confidence = round((1 - best_distance) * 100, 1)
                print(f"  ✅ MATCHED: {best_match['student_name']} ({confidence}%)")
                results.append((
                    best_match["student_id"],
                    best_match["student_name"],
                    best_match["email"],
                    confidence,
                    is_live,
                ))
            else:
                unmatched_count += 1
                print(f"  ⚠️  UNKNOWN FACE: detected but not enrolled in this class (dist={best_distance:.4f})")

        if unmatched_count:
            print(f"🚨 ALERT: {unmatched_count} unrecognized face(s) detected — not enrolled in class {class_id}")

        return results, unmatched_count

    @staticmethod
    def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        dot = np.dot(a, b)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 1.0
        return 1 - dot / (na * nb)

    @staticmethod
    def decode_base64_frame(b64_data: str) -> Optional[np.ndarray]:
        try:
            if "," in b64_data:
                b64_data = b64_data.split(",")[1]
            img_bytes = base64.b64decode(b64_data)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as e:
            print(f"⚠️  Frame decode error: {e}")
            return None