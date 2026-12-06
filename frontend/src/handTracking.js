// MediaPipe's JavaScript library is loaded from a CDN at runtime instead of
// being bundled by webpack (bundling it breaks Create React App builds on
// Vercel, which treat build warnings as errors).
const MEDIAPIPE_VERSION = "1.3.0";
const MEDIAPIPE_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}`;

// Same hand_landmarker.task file the Python scripts use (copied into public/).
const MODEL_URL = `${process.env.PUBLIC_URL}/models/hand_landmarker.task`;

// Must match the Python settings in collect_data.py / recognize.py.
export async function createHandLandmarker() {
  const { FilesetResolver, HandLandmarker } = await import(
    /* webpackIgnore: true */ `${MEDIAPIPE_URL}/vision_bundle.mjs`
  );
  const vision = await FilesetResolver.forVisionTasks(`${MEDIAPIPE_URL}/wasm`);

  const options = {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };

  try {
    return await HandLandmarker.createFromOptions(vision, options);
  } catch (error) {
    // Some browsers/laptops have no WebGL GPU support; fall back to CPU.
    console.warn("GPU hand tracking unavailable, using CPU:", error);
    return HandLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: { ...options.baseOptions, delegate: "CPU" },
    });
  }
}

// Python flips every frame (cv2.flip(frame, 1)) before running MediaPipe,
// so we draw a mirrored copy of the video here to get identical landmarks
// and handedness labels.
export function drawMirroredFrame(video, canvas) {
  if (
    canvas.width !== video.videoWidth ||
    canvas.height !== video.videoHeight
  ) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }

  const context = canvas.getContext("2d", { willReadFrequently: false });
  context.setTransform(-1, 0, 0, 1, canvas.width, 0);
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  context.setTransform(1, 0, 0, 1, 0, 0);

  return canvas;
}

// JavaScript copy of normalize_landmarks() in collect_data.py / api.py.
// Returns 63 numbers: x, y, z for each of the 21 landmarks.
export function normalizeLandmarks(landmarks, handName) {
  const wrist = landmarks[0];

  const coordinates = landmarks.map((point) => [
    point.x - wrist.x,
    point.y - wrist.y,
    point.z - wrist.z,
  ]);

  // Mirror left hands so both hands have a similar orientation.
  if (handName === "Left") {
    coordinates.forEach((point) => {
      point[0] *= -1;
    });
  }

  // Make the data independent of hand size and camera distance.
  const scale = Math.max(
    ...coordinates.map(([x, y, z]) => Math.hypot(x, y, z))
  );

  if (scale > 0) {
    coordinates.forEach((point) => {
      point[0] /= scale;
      point[1] /= scale;
      point[2] /= scale;
    });
  }

  return coordinates.flat();
}

// Pairs of landmark indexes that form the hand skeleton (same as MediaPipe's).
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],         // thumb
  [0, 5], [5, 6], [6, 7], [7, 8],         // index
  [5, 9], [9, 10], [10, 11], [11, 12],    // middle
  [9, 13], [13, 14], [14, 15], [15, 16],  // ring
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20], // pinky + palm
];

// Draws the 21 landmark dots and hand skeleton on the overlay canvas.
export function drawLandmarks(canvas, landmarks, width, height) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }

  const context = canvas.getContext("2d");
  context.clearRect(0, 0, width, height);

  if (!landmarks) {
    return;
  }

  context.strokeStyle = "rgba(255, 255, 255, 0.7)";
  context.lineWidth = Math.max(2, width / 320);

  HAND_CONNECTIONS.forEach(([start, end]) => {
    context.beginPath();
    context.moveTo(landmarks[start].x * width, landmarks[start].y * height);
    context.lineTo(landmarks[end].x * width, landmarks[end].y * height);
    context.stroke();
  });

  context.fillStyle = "#4ade80";
  const radius = Math.max(3, width / 160);

  landmarks.forEach((point) => {
    context.beginPath();
    context.arc(point.x * width, point.y * height, radius, 0, 2 * Math.PI);
    context.fill();
  });
}
