import threading
import time

import requests
from flask import Flask, jsonify
from flask_cors import CORS

from core.config import face_settings
import db
from api.face_routes import face_bp
from services.cctv_service import cctv_manager
from services.session_manager import session_manager
from services.embedding_service import FaceEmbeddingService


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app, resources={r"/*": {"origins": face_settings.ALLOWED_ORIGINS}}, supports_credentials=True)

    db.init_db_pool()

    app.register_blueprint(face_bp)

    @app.route("/")
    def root():
        return jsonify({"service": "Face Recognition Module", "status": "running"})

    @app.route("/health")
    def health():
        return jsonify({"status": "healthy"})

    return app


# ── Background CCTV recognition loop (threading, not asyncio) ──────────────

def _cctv_recognition_loop():
    """
    Runs every RECOGNITION_INTERVAL seconds in a daemon thread.
    For every active class that has a CCTV stream running, grabs the
    latest frame, runs face recognition (SVM + cosine verification), and
    marks matched students present via the backend's internal API.
    """
    time.sleep(5)  # let Flask + DB pool finish starting up
    print("🔄 CCTV recognition loop started")
    service = FaceEmbeddingService()

    while True:
        try:
            for session_info in session_manager.get_all_active():
                class_id = session_info.get("class_id")
                if not class_id or not cctv_manager.is_running(class_id):
                    continue

                frame = cctv_manager.get_latest_frame(class_id)
                if frame is None:
                    continue

                session_id = session_info.get("session_id")
                if not session_id:
                    continue

                try:
                    print(f"📡 [CCTV-AUTO] background loop processing frame — class={class_id}")
                    embeddings = session_manager.get_cached_embeddings(class_id)
                    if not embeddings:
                        embeddings = service.get_class_embeddings(class_id)
                        session_manager.cache_embeddings(class_id, embeddings)

                    matches, unmatched_count = service.recognize_face_in_frame(
                        frame, embeddings, class_id=class_id,
                        check_liveness=False, is_cctv=True,
                    )

                    if unmatched_count:
                        print(
                            f"🚨 ALERT [CCTV-AUTO]: {unmatched_count} unrecognized face(s) "
                            f"in {class_id} — not enrolled in this class."
                        )

                    for student_id, student_name, email, confidence, _ in matches:
                        if session_manager.already_recognized(session_id, student_id):
                            continue
                        if not session_manager.register_candidate_match(session_id, student_id):
                            continue
                        try:
                            resp = requests.post(
                                f"{face_settings.BACKEND_URL}/internal/attendance/mark",
                                json={
                                    "session_id": session_id,
                                    "student_id": str(student_id),
                                    "status": "present",
                                    "source": "cctv",
                                    "confidence": confidence,
                                },
                                timeout=10,
                            )
                            if resp.status_code == 200:
                                session_manager.mark_recognized(session_id, student_id)
                                session_manager.increment_recognition_count(class_id)
                                print(f"📡 CCTV ✅ {student_name} ({confidence}%) → {class_id}")
                        except Exception as e:
                            print(f"⚠️  Mark failed for {student_name}: {e}")

                except Exception as e:
                    print(f"⚠️  CCTV recognition error for {class_id}: {e}")

        except Exception as e:
            print(f"⚠️  Recognition loop error: {e}")

        time.sleep(face_settings.RECOGNITION_INTERVAL)


app = create_app()

# Start the background loop once, when this module is imported by
# gunicorn/flask run — guarded so it doesn't double-start under the
# Flask reloader (which imports this module twice in debug mode).
_loop_thread = threading.Thread(target=_cctv_recognition_loop, daemon=True)
_loop_thread.start()

print("🎥 Face Recognition Module ready")
print(f"   Model: {face_settings.FACE_MODEL}")
print(f"   Detector: {face_settings.FACE_DETECTOR}")
print(f"   Threshold: {face_settings.FACE_DISTANCE_THRESHOLD}")
print(f"   Classifier: {'enabled' if face_settings.CLASSIFIER_ENABLED else 'disabled'} "
      f"(SVM, min {face_settings.MIN_STUDENTS_FOR_CLASSIFIER} students/class)")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=face_settings.PORT, debug=False, threaded=True)