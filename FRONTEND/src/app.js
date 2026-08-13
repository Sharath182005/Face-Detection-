const API_BASE_URL = "http://localhost:8001";

export async function startSession({
  sessionId,
  classId,
  teacherId,
}) {
  const response = await fetch(`${API_BASE_URL}/face/session/start`, {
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
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Failed to start session");
  }

  return data;
}

export async function endSession(classId) {
  const response = await fetch(`${API_BASE_URL}/face/session/end`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      class_id: classId,
    }),
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Failed to end session");
  }

  return data;
}

export async function processFrame({
  classId,
  sessionId,
  frameBase64,
}) {
  const response = await fetch(`${API_BASE_URL}/face/process-frame`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      class_id: classId,
      session_id: sessionId,
      frame_b64: frameBase64,
    }),
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Frame processing failed");
  }

  return data;
}

export async function enrollStudent({
  studentId,
  photos,
}) {
  const formData = new FormData();

  formData.append("student_id", studentId);

  photos.forEach((photo) => {
    formData.append("photo", photo);
  });

  const response = await fetch(`${API_BASE_URL}/face/enroll`, {
    method: "POST",
    body: formData,
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Enrollment failed");
  }

  return data;
}

export async function processPhotoAttendance({
  sessionId,
  classId,
  photo,
}) {
  const formData = new FormData();

  formData.append("session_id", sessionId);
  formData.append("class_id", classId);
  formData.append("photo", photo);

  const response = await fetch(
    `${API_BASE_URL}/face/photo-attendance`,
    {
      method: "POST",
      body: formData,
    }
  );

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Photo attendance failed");
  }

  return data;
}

export async function getEnrolledCount(classId) {
  const response = await fetch(
    `${API_BASE_URL}/face/students/${classId}/enrolled-count`
  );

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Could not get enrolled count");
  }

  return data;
}

export { API_BASE_URL };