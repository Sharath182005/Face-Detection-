import { useEffect, useRef, useState } from "react";
import "../index.css";

const JSS_LOGO =
  "https://iccs2025.jssateb.ac.in/img/COLLEGE%20LOGO3.png";

function FaceRecognition() {
  const [activeTab, setActiveTab] = useState("webcam");

  const [cameraStarted, setCameraStarted] = useState(false);
  const [sessionActive, setSessionActive] = useState(false);

  // CCTV / RTSP state
  const [cctvActive, setCctvActive] = useState(false);
  const [cctvProcessing, setCctvProcessing] = useState(false);
  const [rtspUrl, setRtspUrl] = useState("");
  const [cameraBrand, setCameraBrand] = useState("tvt");
  const [cctvStreamKey, setCctvStreamKey] = useState(Date.now());

  const [photos, setPhotos] = useState([]);

  // Photo attendance state
  const [photoAttendanceFile, setPhotoAttendanceFile] = useState(null);
  const [photoAttendanceResults, setPhotoAttendanceResults] = useState([]);
  const [photoFacesDetected, setPhotoFacesDetected] = useState(0);
  const [photoUnknownFaces, setPhotoUnknownFaces] = useState(0);
  const [photoProcessing, setPhotoProcessing] = useState(false);

  // Database class CS101 has class_id = 1
  const [classId, setClassId] = useState("1");
  const [sessionId, setSessionId] = useState("sess001");
  const [teacherId, setTeacherId] = useState("T1");

  const [recognitionResults, setRecognitionResults] = useState([]);
  const [facesDetected, setFacesDetected] = useState(0);
  const [unknownFaces, setUnknownFaces] = useState(0);

  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");

  // Camera references
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const fileInputRef = useRef(null);
  const enrollmentInputRef = useRef(null);

  const mediaStreamRef = useRef(null);

  // =========================================================
  // START CAMERA
  // =========================================================
const startCamera = async () => {
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setMessage("Your browser does not support camera access.");
      return;
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: "user",
      },
      audio: false,
    });

    mediaStreamRef.current = stream;

    // First tell React that the camera has started.
    // The useEffect below will attach the stream to <video>.
    setCameraStarted(true);

    setMessage("Camera started.");
  } catch (error) {
    console.error("Camera access error:", error);

    if (error.name === "NotAllowedError") {
      setMessage(
        "Camera permission was denied. Please allow camera access in your browser."
      );
    } else if (error.name === "NotFoundError") {
      setMessage("No camera was found on this computer.");
    } else {
      setMessage(
        `Unable to access camera: ${error.message || "Unknown error"}`
      );
    }
  }
};
useEffect(() => {
  if (!cameraStarted) {
    return;
  }

  const video = videoRef.current;
  const stream = mediaStreamRef.current;

  if (!video || !stream) {
    console.error("Video element or camera stream is missing.");
    return;
  }

  video.srcObject = stream;

  const playVideo = async () => {
    try {
      await video.play();
      console.log("✅ Webcam video is playing");
    } catch (error) {
      console.error("❌ Video play error:", error);
      setMessage("Camera started, but video could not be displayed.");
    }
  };

  playVideo();

  return () => {
    // Don't stop the stream here.
    // stopCamera() handles stopping it.
  };
}, [cameraStarted]);

  // =========================================================
  // STOP CAMERA
  // =========================================================

  const stopCamera = () => {
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => {
        track.stop();
      });

      mediaStreamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    setCameraStarted(false);
    setMessage("Camera stopped.");
  };

  // =========================================================
  // START ATTENDANCE SESSION
  // =========================================================

  const startSession = async () => {
    try {
      setLoading(true);
      setMessage("");

      const response = await fetch(
        "http://localhost:8001/face/session/start",
        {
          method: "POST",

          headers: {
            "Content-Type": "application/json",
          },

          body: JSON.stringify({
            session_id: sessionId,
            class_id: classId,
            teacher_id: teacherId,
            use_cctv: false,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Failed to start session"
        );
      }

      console.log("Session started:", data);

      setSessionActive(true);

      setMessage(
        `Recognition active. ${
          data.enrolled_students || 0
        } students enrolled.`
      );
    } catch (error) {
      console.error("Session start error:", error);

      setMessage(error.message);
    } finally {
      setLoading(false);
    }
  };

  // =========================================================
  // END ATTENDANCE SESSION
  // =========================================================

  const endSession = async () => {
    try {
      setLoading(true);

      const response = await fetch(
        "http://localhost:8001/face/session/end",
        {
          method: "POST",

          headers: {
            "Content-Type": "application/json",
          },

          body: JSON.stringify({
            class_id: classId,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Failed to end session"
        );
      }

      console.log("Session ended:", data);

      setSessionActive(false);

      setMessage("Recognition session ended.");
    } catch (error) {
      console.error("Session end error:", error);

      setMessage(error.message);
    } finally {
      setLoading(false);
    }
  };

  // =========================================================
  // CAPTURE WEBCAM FRAME AND SEND TO FLASK
  // =========================================================

  const captureAndSendFrame = async () => {
    if (!videoRef.current) {
      setMessage("Camera is not available.");
      return;
    }

    if (!sessionActive) {
      setMessage("Start the recognition session first.");
      return;
    }

    try {
      setLoading(true);
      setMessage("");

      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (!canvas) {
        setMessage("Canvas is not available.");
        return;
      }

      if (!video.videoWidth || !video.videoHeight) {
        setMessage("Camera frame is not ready yet.");
        return;
      }

      // Set canvas size to camera size
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;

      const context = canvas.getContext("2d");

      if (!context) {
        throw new Error("Could not access canvas.");
      }

      // Capture current webcam frame
      context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
      );

      // Convert frame to Base64
      const frameBase64 = canvas
        .toDataURL("image/jpeg", 0.8)
        .split(",")[1];

      console.log("Sending frame to Flask...");

      // Send frame to backend
      const response = await fetch(
        "http://localhost:8001/face/process-frame",
        {
          method: "POST",

          headers: {
            "Content-Type": "application/json",
          },

          body: JSON.stringify({
            class_id: classId,
            session_id: sessionId,
            frame_b64: frameBase64,
          }),
        }
      );

      const data = await response.json();

      console.log(
        "Face recognition response:",
        data
      );

      if (!response.ok) {
        throw new Error(
          data.detail || "Face recognition failed"
        );
      }

      // Update face count
      setFacesDetected(
        data.faces_detected || 0
      );

      // Update unknown faces
      setUnknownFaces(
        data.unknown_faces_detected || 0
      );

      // Add newly recognized students
      if (data.new_recognitions?.length) {
        setRecognitionResults((previous) => [
          ...data.new_recognitions,
          ...previous,
        ]);
      }

      if (data.alert) {
        setMessage(data.alert);
      } else {
        setMessage(
          `${
            data.new_recognitions?.length || 0
          } student(s) recognized.`
        );
      }
    } catch (error) {
      console.error(
        "Frame processing error:",
        error
      );

      setMessage(
        error.message ||
          "Face recognition failed."
      );
    } finally {
      setLoading(false);
    }
  };

  // =========================================================
  // CCTV / RTSP
  // =========================================================

  const startCCTV = async () => {
    if (!rtspUrl.trim()) {
      setMessage("Enter the CCTV RTSP URL first.");
      return;
    }

    if (!classId.trim() || !sessionId.trim() || !teacherId.trim()) {
      setMessage("Enter Class ID, Session ID and Teacher ID first.");
      return;
    }

    try {
      setLoading(true);
      setMessage("");

      const response = await fetch(
        "http://localhost:8001/face/session/start",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            session_id: sessionId,
            class_id: classId,
            teacher_id: teacherId,
            use_cctv: true,
            rtsp_url: rtspUrl.trim(),
            nvr_brand: cameraBrand,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Failed to start CCTV session"
        );
      }

      if (
        !data.cctv_active ||
        !data.cctv_mode ||
        data.cctv_mode === "none"
      ) {
        setCctvActive(false);
        setSessionActive(Boolean(data.success));
        throw new Error(
          "Recognition session started, but CCTV could not connect. Check the RTSP URL and stream path."
        );
      }

      setSessionActive(true);
      setCctvActive(true);
      setCctvStreamKey(Date.now());

      setMessage(
        `CCTV connected. ${
          data.enrolled_students || 0
        } students enrolled.`
      );
    } catch (error) {
      console.error("CCTV start error:", error);
      setMessage(
        error.message || "Unable to connect to CCTV."
      );
    } finally {
      setLoading(false);
    }
  };

  const stopCCTV = async () => {
    try {
      setLoading(true);

      const response = await fetch(
        "http://localhost:8001/face/session/end",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            class_id: classId,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Failed to stop CCTV session"
        );
      }

      setCctvActive(false);
      setSessionActive(false);
      setMessage(
        "CCTV disconnected and recognition session ended."
      );
    } catch (error) {
      console.error("CCTV stop error:", error);
      setMessage(
        error.message || "Unable to stop CCTV."
      );
    } finally {
      setLoading(false);
    }
  };

  const processCCTVFrame = async () => {
    if (!sessionActive || !cctvActive) {
      setMessage(
        "Connect CCTV and start the recognition session first."
      );
      return;
    }

    try {
      setCctvProcessing(true);
      setMessage("");

      const response = await fetch(
        `http://localhost:8001/face/cctv/process-now/${encodeURIComponent(
          classId
        )}`,
        {
          method: "POST",
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail ||
            data.error ||
            "CCTV recognition failed"
        );
      }

      setFacesDetected(data.faces_detected || 0);
      setUnknownFaces(
        data.unknown_faces_detected || 0
      );

      if (data.new_recognitions?.length) {
        setRecognitionResults((previous) => [
          ...data.new_recognitions,
          ...previous,
        ]);
      }

      if (data.alert) {
        setMessage(data.alert);
      } else if (data.new_recognitions?.length) {
        setMessage(
          `${data.new_recognitions.length} student(s) recognized and attendance processed.`
        );
      } else if (data.faces_detected > 0) {
        setMessage(
          `${data.faces_detected} face(s) detected. No new attendance was recorded.`
        );
      } else {
        setMessage(
          "No face detected in the latest CCTV frame."
        );
      }

      setCctvStreamKey(Date.now());
    } catch (error) {
      console.error("CCTV processing error:", error);
      setMessage(
        error.message || "CCTV recognition failed."
      );
    } finally {
      setCctvProcessing(false);
    }
  };

  const refreshCCTVFeed = () => {
    setCctvStreamKey(Date.now());
  };

  // =========================================================
  // PHOTO UPLOAD
  // =========================================================

  const handlePhotoUpload = (event) => {
    const files = Array.from(
      event.target.files || []
    );

    if (files.length > 4) {
      alert(
        "Please select a maximum of 4 photos."
      );

      return;
    }

    setPhotos(files);
  };

  // =========================================================
  // PHOTO ATTENDANCE
  // =========================================================

  const handlePhotoAttendanceSelect = (event) => {
    const file = event.target.files?.[0];

    if (!file) {
      return;
    }

    if (!file.type.startsWith("image/")) {
      setMessage("Please select an image file.");
      return;
    }

    setPhotoAttendanceFile(file);
    setPhotoAttendanceResults([]);
    setPhotoFacesDetected(0);
    setPhotoUnknownFaces(0);
    setMessage(`Photo selected: ${file.name}`);
  };

  const processPhotoAttendance = async () => {
    if (!photoAttendanceFile) {
      setMessage("Please select a classroom photo first.");
      return;
    }

    if (!sessionActive) {
      setMessage("Start the recognition session first.");
      return;
    }

    try {
      setPhotoProcessing(true);
      setMessage("");

      const formData = new FormData();
      formData.append("session_id", sessionId);
      formData.append("class_id", classId);
      formData.append("photo", photoAttendanceFile);

      console.log("Sending classroom photo to Flask...");

      const response = await fetch(
        "http://localhost:8001/face/photo-attendance",
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      console.log("Photo attendance response:", data);

      if (!response.ok) {
        throw new Error(
          data.detail || "Photo attendance processing failed."
        );
      }

      setPhotoFacesDetected(data.faces_detected || 0);
      setPhotoUnknownFaces(data.unmatched_faces || 0);
      setPhotoAttendanceResults(data.matched || []);

      if (data.alert) {
        setMessage(data.alert);
      } else {
        setMessage(
          `${data.matched?.length || 0} student(s) recognized from the photo.`
        );
      }
    } catch (error) {
      console.error("Photo attendance error:", error);
      setMessage(
        error.message || "Photo attendance processing failed."
      );
    } finally {
      setPhotoProcessing(false);
    }
  };

  // =========================================================
  // PAGE
  // =========================================================

  return (
    <div className="erp-layout">

      {/* ================= SIDEBAR ================= */}

      <aside className="erp-sidebar">

        <div className="sidebar-brand">

          <img
            className="jss-logo"
            src={JSS_LOGO}
            alt="JSS ATE Bengaluru"
          />

          <h1>Smart Attend</h1>

          <p>Admin Panel</p>

        </div>

        <nav className="sidebar-navigation">

          <a href="#" className="sidebar-link">
            Dashboard
          </a>

          <a href="#" className="sidebar-link">
            Students
          </a>

          <a href="#" className="sidebar-link">
            Faculty
          </a>

          <a href="#" className="sidebar-link">
            Subjects
          </a>

          <a href="#" className="sidebar-link">
            Classes
          </a>

          <a
            href="#"
            className="sidebar-link active"
          >
            Attendance
          </a>

          <a href="#" className="sidebar-link">
            Settings
          </a>

        </nav>

        <button className="logout-button">
          Logout
        </button>

      </aside>


      {/* ================= MAIN ================= */}

      <main className="erp-main">

        {/* ================= HEADER ================= */}

        <section className="erp-header">

          <div className="page-heading">

            <div className="breadcrumb">
              JSS Smart Attend
            </div>

            <h2>
              Face Recognition
            </h2>

            <p>
              Face recognition based attendance
              module.
            </p>

          </div>

          <div className="profile-area">

            <img
              className="profile-logo"
              src={JSS_LOGO}
              alt="JSS"
            />

            <div>
              <strong>ADMIN001</strong>
              <span>
                admin@college.edu
              </span>
            </div>

          </div>

        </section>


        {/* ================= CONFIGURATION ================= */}

        <section className="erp-card configuration-card">

          <div className="card-heading">

            <div>

              <h3>
                Face Recognition Configuration
              </h3>

              <p>
                Configure the recognition session.
              </p>

            </div>

            <div className="status-group">

              <div className="status-item">

                <span>Session</span>

                <b
                  className={
                    sessionActive
                      ? "status active"
                      : "status"
                  }
                >
                  {sessionActive
                    ? "Active"
                    : "Inactive"}
                </b>

              </div>

              <div className="status-item">

                <span>CCTV</span>

                <b className="status">
                  Idle
                </b>

              </div>

            </div>

          </div>


          <div className="configuration-grid">

            <label className="erp-input-group">

              <span>API Base URL</span>

              <input
                type="text"
                value="http://localhost:8001"
                readOnly
              />

            </label>


            <label className="erp-input-group">

              <span>Class ID</span>

              <input
                type="text"
                value={classId}
                onChange={(e) =>
                  setClassId(e.target.value)
                }
              />

            </label>


            <label className="erp-input-group">

              <span>Session ID</span>

              <input
                type="text"
                value={sessionId}
                onChange={(e) =>
                  setSessionId(e.target.value)
                }
              />

            </label>


            <label className="erp-input-group">

              <span>Teacher ID</span>

              <input
                type="text"
                value={teacherId}
                onChange={(e) =>
                  setTeacherId(e.target.value)
                }
              />

            </label>

          </div>

        </section>


        {/* ================= RECOGNITION MODULE ================= */}

        <section className="erp-card module-card">

          {/* TABS */}

          <div className="module-tabs">

            <button
              className={
                activeTab === "webcam"
                  ? "module-tab active"
                  : "module-tab"
              }
              onClick={() =>
                setActiveTab("webcam")
              }
            >
              Webcam
            </button>


            <button
              className={
                activeTab === "cctv"
                  ? "module-tab active"
                  : "module-tab"
              }
              onClick={() =>
                setActiveTab("cctv")
              }
            >
              CCTV / RTSP
            </button>


            <button
              className={
                activeTab === "photo"
                  ? "module-tab active"
                  : "module-tab"
              }
              onClick={() =>
                setActiveTab("photo")
              }
            >
              Photo Upload
            </button>


            <button
              className={
                activeTab === "enrollment"
                  ? "module-tab active"
                  : "module-tab"
              }
              onClick={() =>
                setActiveTab("enrollment")
              }
            >
              Student Enrollment
            </button>

          </div>


          {/* ================= WEBCAM ================= */}

          {activeTab === "webcam" && (

            <div className="recognition-layout">

              {/* LEFT */}

              <div className="module-left">

                <div className="module-title">

                  <div>

                    <h3>
                      Webcam Recognition
                    </h3>

                    <p>
                      Use the browser webcam for
                      face recognition.
                    </p>

                  </div>

                </div>


                <div className="camera-box">

                  {cameraStarted ? (

                    <div className="camera-active">

                      {/* REAL WEBCAM */}

                      <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className="camera-video"
                      />

                      <div className="viewfinder">

                        <span className="corner top-left"></span>

                        <span className="corner top-right"></span>

                        <span className="corner bottom-left"></span>

                        <span className="corner bottom-right"></span>

                      </div>

                      <span className="camera-preview-text">
                        CAMERA ACTIVE
                      </span>

                    </div>

                  ) : (

                    <div className="camera-placeholder">

                      <div className="camera-icon">
                        ○
                      </div>

                      <strong>
                        Camera not started
                      </strong>

                      <span>
                        Start the camera to begin
                        recognition.
                      </span>

                    </div>

                  )}

                </div>


                {/* HIDDEN CANVAS */}

                <canvas
                  ref={canvasRef}
                  style={{
                    display: "none",
                  }}
                />


                {/* BUTTONS */}

                <div className="module-actions">

                  {!cameraStarted ? (

                    <button
                      className="blue-button"
                      onClick={startCamera}
                    >
                      Start Camera
                    </button>

                  ) : (

                    <button
                      className="red-button"
                      onClick={stopCamera}
                    >
                      Stop Camera
                    </button>

                  )}


                  {!sessionActive ? (

                    <button
                      className="blue-button"
                      onClick={startSession}
                      disabled={loading}
                    >
                      {loading
                        ? "Starting..."
                        : "Start Session"}
                    </button>

                  ) : (

                    <button
                      className="red-button"
                      onClick={endSession}
                      disabled={loading}
                    >
                      {loading
                        ? "Ending..."
                        : "End Session"}
                    </button>

                  )}


                  <button
                    className="gray-button"
                    disabled={
                      !cameraStarted ||
                      !sessionActive ||
                      loading
                    }
                    onClick={
                      captureAndSendFrame
                    }
                  >
                    {loading
                      ? "Processing..."
                      : "Capture & Send Frame"}
                  </button>

                </div>


                {/* STATUS MESSAGE */}

                {message && (
                  <p className="recognition-message">
                    {message}
                  </p>
                )}

              </div>


              {/* RIGHT */}

              <RecognitionResults
                facesDetected={
                  facesDetected
                }
                recognitionResults={
                  recognitionResults
                }
                unknownFaces={
                  unknownFaces
                }
              />

            </div>

          )}


          {/* ================= CCTV ================= */}
          {activeTab === "cctv" && (
            <div className="recognition-layout">
              <div className="module-left">
                <div className="module-title">
                  <div>
                    <h3>CCTV / RTSP Recognition</h3>
                    <p>
                      Connect the attendance system to the college CCTV
                      camera. The backend handles the RTSP stream.
                    </p>
                  </div>

                  <span
                    className={
                      cctvActive
                        ? "status active"
                        : "status"
                    }
                  >
                    {cctvActive ? "CCTV LIVE" : "CCTV IDLE"}
                  </span>
                </div>

                <div className="student-form">
                  <label className="erp-input-group">
                    <span>RTSP URL</span>
                    <input
                      type="text"
                      value={rtspUrl}
                      onChange={(e) =>
                        setRtspUrl(e.target.value)
                      }
                      placeholder="rtsp://username:password@camera-ip:554/stream-path"
                      disabled={cctvActive || loading}
                    />
                  </label>

                  <label className="erp-input-group">
                    <span>Camera Brand</span>
                    <select
                      value={cameraBrand}
                      onChange={(e) =>
                        setCameraBrand(e.target.value)
                      }
                      disabled={cctvActive || loading}
                    >
                      <option value="tvt">TVT</option>
                      <option value="hikvision">
                        Hikvision
                      </option>
                      <option value="dahua">Dahua</option>
                      <option value="cpplus">CP Plus</option>
                      <option value="generic">
                        Generic
                      </option>
                    </select>
                  </label>
                </div>

                <div className="camera-box">
                  {cctvActive ? (
                    <div className="camera-active">
                      <img
                        src={`http://localhost:8001/face/cctv/stream/${encodeURIComponent(
                          classId
                        )}?t=${cctvStreamKey}`}
                        alt="Live CCTV stream"
                        className="camera-video"
                        onError={() =>
                          setMessage(
                            "CCTV is connected but the live stream could not be displayed."
                          )
                        }
                      />

                      <div className="viewfinder">
                        <span className="corner top-left"></span>
                        <span className="corner top-right"></span>
                        <span className="corner bottom-left"></span>
                        <span className="corner bottom-right"></span>
                      </div>

                      <span className="camera-preview-text">
                        CCTV LIVE
                      </span>
                    </div>
                  ) : (
                    <div className="camera-placeholder">
                      <div className="camera-icon">
                        ◉
                      </div>
                      <strong>
                        CCTV not connected
                      </strong>
                      <span>
                        Enter the RTSP URL and connect the
                        camera.
                      </span>
                    </div>
                  )}
                </div>

                <div className="module-actions">
                  {!cctvActive ? (
                    <button
                      className="blue-button"
                      onClick={startCCTV}
                      disabled={loading}
                    >
                      {loading
                        ? "Connecting..."
                        : "Connect CCTV"}
                    </button>
                  ) : (
                    <>
                      <button
                        className="red-button"
                        onClick={stopCCTV}
                        disabled={
                          loading || cctvProcessing
                        }
                      >
                        Disconnect CCTV
                      </button>

                      <button
                        className="blue-button"
                        onClick={refreshCCTVFeed}
                        disabled={cctvProcessing}
                      >
                        Refresh Feed
                      </button>

                      <button
                        className="gray-button"
                        onClick={processCCTVFrame}
                        disabled={
                          cctvProcessing || loading
                        }
                      >
                        {cctvProcessing
                          ? "Recognizing..."
                          : "Recognize CCTV Frame"}
                      </button>
                    </>
                  )}
                </div>

                {cctvActive && (
                  <p className="recognition-message">
                    CCTV is connected. Click{" "}
                    <strong>
                      Recognize CCTV Frame
                    </strong>{" "}
                    to process the latest CCTV frame and
                    mark attendance.
                  </p>
                )}

                {message && (
                  <p className="recognition-message">
                    {message}
                  </p>
                )}
              </div>

              <RecognitionResults
                facesDetected={facesDetected}
                recognitionResults={
                  recognitionResults
                }
                unknownFaces={unknownFaces}
              />
            </div>
          )}

          {/* ================= PHOTO ATTENDANCE ================= */}

          {activeTab === "photo" && (
            <div className="recognition-layout">

              {/* LEFT */}
              <div className="module-left">

                <div className="module-title">
                  <div>
                    <h3>Photo Upload</h3>
                    <p>
                      Upload a classroom photo for face recognition
                      and attendance.
                    </p>
                  </div>
                </div>

                <div className="enrollment-box">

                  <label className="upload-button">
                    {photoAttendanceFile
                      ? "Change Classroom Photo"
                      : "Select Classroom Photo"}

                    <input
                      type="file"
                      accept="image/*"
                      hidden
                      onChange={handlePhotoAttendanceSelect}
                    />
                  </label>

                  {photoAttendanceFile && (
                    <div
                      style={{
                        marginTop: "20px",
                        padding: "16px",
                        border: "1px solid #dbe3ee",
                        borderRadius: "10px",
                        background: "#f8fafc",
                      }}
                    >
                      <strong>Selected Photo</strong>

                      <p
                        style={{
                          marginTop: "8px",
                          marginBottom: 0,
                          color: "#64748b",
                        }}
                      >
                        {photoAttendanceFile.name}
                      </p>
                    </div>
                  )}

                </div>

                <div className="module-actions">
                  <button
                    className="blue-button"
                    onClick={processPhotoAttendance}
                    disabled={
                      !photoAttendanceFile ||
                      !sessionActive ||
                      photoProcessing
                    }
                  >
                    {photoProcessing
                      ? "Processing Photo..."
                      : "Recognize & Mark Attendance"}
                  </button>
                </div>

                {!sessionActive && (
                  <p className="recognition-message">
                    Start the recognition session before processing a photo.
                  </p>
                )}

                {message && (
                  <p className="recognition-message">
                    {message}
                  </p>
                )}

                {photoAttendanceFile && (
                  <div
                    style={{
                      marginTop: "24px",
                      display: "grid",
                      gridTemplateColumns: "repeat(3, 1fr)",
                      gap: "12px",
                    }}
                  >
                    <div className="result-box">
                      <span>Faces Detected</span>
                      <strong>{photoFacesDetected}</strong>
                    </div>

                    <div className="result-box">
                      <span>Recognized</span>
                      <strong>{photoAttendanceResults.length}</strong>
                    </div>

                    <div className="result-box">
                      <span>Unknown</span>
                      <strong>{photoUnknownFaces}</strong>
                    </div>
                  </div>
                )}

              </div>

              {/* RIGHT */}
              <div className="module-left">

                <div className="module-title">
                  <div>
                    <h3>Photo Recognition Results</h3>
                    <p>
                      Students recognized from the classroom photo.
                    </p>
                  </div>
                </div>

                {photoAttendanceResults.length === 0 ? (
                  <div className="activity-empty">
                    {photoProcessing
                      ? "Processing classroom photo..."
                      : "No photo recognition results yet."}
                  </div>
                ) : (
                  <div className="quality-list">
                    {photoAttendanceResults.map((student, index) => (
                      <div
                        key={`${student.student_id || "student"}-${index}`}
                        style={{
                          padding: "16px",
                          marginBottom: "10px",
                          border: "1px solid #dbe3ee",
                          borderRadius: "10px",
                          background: "#f8fafc",
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                          }}
                        >
                          <div>
                            <strong>
                              {student.student_name || "Unknown Student"}
                            </strong>

                            <div
                              style={{
                                marginTop: "5px",
                                color: "#64748b",
                                fontSize: "14px",
                              }}
                            >
                              {student.student_id || "N/A"}
                            </div>
                          </div>

                          <div style={{ textAlign: "right" }}>
                            <strong>
                              {student.confidence ?? 0}%
                            </strong>

                            <div
                              style={{
                                color: "#16a34a",
                                fontSize: "13px",
                                marginTop: "4px",
                              }}
                            >
                              PRESENT
                            </div>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

              </div>

            </div>
          )}

          {/* ================= STUDENT ENROLLMENT ================= */}

          {activeTab === "enrollment" && (

            <div className="recognition-layout">

              {/* LEFT */}

              <div className="module-left">

                <div className="module-title">

                  <div>

                    <h3>
                      Student Enrollment
                    </h3>

                    <p>
                      Capture 4 photos for student
                      enrollment.
                    </p>

                  </div>

                </div>


                <div className="student-form">

                  <label className="erp-input-group">

                    <span>Student ID</span>

                    <input
                      placeholder="Enter student ID"
                    />

                  </label>


                  <label className="erp-input-group">

                    <span>Student Name</span>

                    <input
                      placeholder="Enter student name"
                    />

                  </label>


                  <label className="erp-input-group">

                    <span>Department</span>

                    <input
                      defaultValue="Computer Science"
                    />

                  </label>


                  <label className="erp-input-group">

                    <span>Section</span>

                    <input
                      defaultValue="A"
                    />

                  </label>

                </div>


                <div className="enrollment-box">

                  <label className="upload-button">

                    Upload 4 Photos

                    <input
                      ref={enrollmentInputRef}
                      type="file"
                      accept="image/*"
                      multiple
                      hidden
                      onChange={
                        handlePhotoUpload
                      }
                    />

                  </label>


                  <div className="enrollment-progress">

                    <div className="progress-header">

                      <span>
                        Enrollment Photos
                      </span>

                      <strong>
                        {photos.length} / 4
                      </strong>

                    </div>


                    <div className="progress-track">

                      <div
                        className="progress-bar"
                        style={{
                          width: `${
                            (photos.length / 4) *
                            100
                          }%`,
                        }}
                      />

                    </div>


                    <div className="photo-slots">

                      {[0, 1, 2, 3].map(
                        (index) => (

                          <div
                            key={index}
                            className={
                              photos[index]
                                ? "photo-slot filled"
                                : "photo-slot"
                            }
                          >
                            {photos[index]
                              ? "✓"
                              : `Photo ${
                                  index + 1
                                }`}
                          </div>

                        )
                      )}

                    </div>

                  </div>

                </div>


                <button
                  className="blue-button enroll-button"
                >
                  Enroll Student
                </button>

              </div>


              {/* RIGHT */}

              <div className="module-left">

                <div className="module-title">

                  <div>

                    <h3>
                      Face Quality Validation
                    </h3>

                    <p>
                      Live face quality indicators.
                    </p>

                  </div>

                </div>


                <div className="quality-list">

                  <QualityRow
                    label="Lighting"
                  />

                  <QualityRow
                    label="Face Sharpness"
                  />

                  <QualityRow
                    label="Face Size"
                  />

                  <QualityRow
                    label="Head Pose"
                  />

                  <QualityRow
                    label="Single Face Detection"
                  />

                  <QualityRow
                    label="Mask Detection"
                  />

                  <QualityRow
                    label="Blur Detection"
                  />

                </div>

              </div>

            </div>

          )}

        </section>


        {/* ================= ACTIVITY ================= */}

        <section className="erp-card configuration-card">

          <div className="module-title">

            <div>

              <h3>
                Activity Log
              </h3>

              <p>
                Recognition activity and system
                events.
              </p>

            </div>

          </div>


          <div className="activity-empty">
            No activity yet.
          </div>

        </section>

      </main>

    </div>
  );
}


// =====================================================
// RECOGNITION RESULTS
// =====================================================

function RecognitionResults({
  facesDetected,
  recognitionResults,
  unknownFaces,
}) {
  return (

    <div className="module-right">

      <div className="result-card">

        <div className="module-title">

          <div>

            <h3>
              Recognition Results
            </h3>

            <p>
              Latest face recognition results.
            </p>

          </div>

        </div>


        <div className="result-summary">

          <div className="result-box">

            <span>
              Total Faces Detected
            </span>

            <strong>
              {facesDetected}
            </strong>

          </div>


          <div className="result-box">

            <span>
              Recognized Students
            </span>

            <strong>
              {recognitionResults.length}
            </strong>

          </div>

        </div>


        {unknownFaces > 0 && (

          <div className="empty-results">
            ⚠️ {unknownFaces} unknown face(s)
            detected.
          </div>

        )}


        {recognitionResults.length === 0 ? (

          <div className="empty-results">
            No recognition results yet.
          </div>

        ) : (

          <div className="recognition-list">

            {recognitionResults.map(
              (student, index) => (

                <div
                  key={`${student.student_id}-${index}`}
                  className="recognition-item"
                >

                  <div>

                    <strong>
                      {student.student_name}
                    </strong>

                    <span>
                      {student.student_id}
                    </span>

                  </div>

                  <strong>
                    {student.confidence}%
                  </strong>

                </div>

              )
            )}

          </div>

        )}

      </div>

    </div>

  );
}


// =====================================================
// QUALITY ROW
// =====================================================

function QualityRow({ label }) {

  return (

    <div className="quality-row">

      <span>
        {label}
      </span>

      <strong className="waiting">
        Waiting
      </strong>

    </div>

  );
}


export default FaceRecognition;