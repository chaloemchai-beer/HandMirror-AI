/**
 * HandMirror AI — Hand Dexterity Analyzer
 * Detects Learned Non-Use in elderly patients using MediaPipe Hands.
 *
 * Architecture:
 *   Landing → Camera Setup → Test Area (3 tests × 2 hands) → Results Dashboard
 *
 * Dependencies (loaded via <script> / import):
 *   - MediaPipe Tasks Vision (ES module)
 *   - Chart.js (global UMD)
 */

// ─── MediaPipe Imports ──────────────────────────────────────────────────────
import {
  HandLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

// ─── Constants ──────────────────────────────────────────────────────────────
const TEST_DURATION_MS = 8_000;      // 8 seconds per hand per test
const COUNTDOWN_SECONDS = 3;         // 3-2-1 countdown before each test
const NUM_TESTS = 3;
const TARGET_HIT_RADIUS = 0.07;      // normalised distance for a hit
const GUIDE_CIRCLE_RADIUS_FRAC = 0.20; // fraction of canvas for guide circle

// Hand-landmark connections for drawing
const HAND_CONNECTIONS = [
  // Thumb
  [0, 1], [1, 2], [2, 3], [3, 4],
  // Index
  [5, 6], [6, 7], [7, 8],
  // Middle
  [9, 10], [10, 11], [11, 12],
  // Ring
  [13, 14], [14, 15], [15, 16],
  // Pinky
  [17, 18], [18, 19], [19, 20],
  // Palm
  [0, 5], [0, 9], [0, 13], [0, 17], [5, 9], [9, 13], [13, 17],
];

// ─── State ──────────────────────────────────────────────────────────────────
const state = {
  currentSection: "landing",
  currentTest: 0,          // 0, 1, 2
  currentHand: "right",    // 'right' | 'left'
  stream: null,
  handLandmarker: null,
  animationFrameId: null,
  testRunning: false,
  testStartTime: 0,

  // Per-hand raw results
  results: {
    left:  { tapping: null, target: null, circle: null },
    right: { tapping: null, target: null, circle: null },
  },
  // Per-hand computed scores
  scores: { left: null, right: null },

  // Transient test state (reset each run)
  tapState: null,
  targetState: null,
  openCloseState: null,
  
  // Setup auto-start state
  handsUpStartTime: 0,
  setupComplete: false,
};

// ─── DOM References ─────────────────────────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const sections        = $$(".section");
const loadingScreen   = $("#loading-screen");
const loadingStatus   = $("#loading-status");
const loaderProgress  = $("#loader-progress");
const appEl           = $("#app");

const video           = $("#test-video");
const setupVideo      = $("#setup-video");
const canvas          = $("#test-canvas");
const setupCanvas     = $("#setup-canvas");
const ctx             = canvas.getContext("2d");
const setupCtx        = setupCanvas.getContext("2d");

const startBtn        = $("#start-btn");
const readyBtn        = $("#ready-btn");
const switchBtn       = $("#switch-btn");
const restartBtn      = $("#restart-btn");
const exportBtn       = $("#export-btn");

const countdownOverlay = $("#countdown-overlay");
const countdownNum     = $("#countdown-num");

const testTitle       = $("#test-title");
const testInstruction = $("#test-desc");
const metricLabel     = $("#metric-label");
const metricValue     = $("#metric-value");
const targetDot       = $("#target-dot");
const guideCanvas     = $("#guide-canvas");
const switchTitle     = $("#switch-title");
const switchDesc      = $("#switch-text");
const handIndicator   = $("#test-hand");
const progressFill    = $("#progress-fill");
const timerDisplay    = $("#timer-display");

// ─── Initialisation ─────────────────────────────────────────────────────────
async function initMediaPipe() {
  try {
    updateLoading("กำลังโหลดโมดูล Vision…", 10);
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
    );

    updateLoading("กำลังโหลดโมเดล Hand Landmarker…", 40);
    state.handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });

    updateLoading("พร้อมแล้ว!", 100);
    await sleep(400);

    // Hide loading, show app
    loadingScreen.classList.add("fade-out");
    setTimeout(() => {
      loadingScreen.style.display = "none";
      appEl.classList.remove("hidden");
    }, 600);
  } catch (err) {
    console.error("MediaPipe init error:", err);
    updateLoading("เกิดข้อผิดพลาด: " + err.message, 0);
  }
}

function updateLoading(text, pct) {
  if (loadingStatus) loadingStatus.textContent = text;
  if (loaderProgress) loaderProgress.style.width = pct + "%";
}

// ─── Text-to-Speech (Voice Feedback) ────────────────────────────────────────
function speak(text) {
  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel(); // Stop any ongoing speech
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "th-TH";
    utterance.rate = 1.0;
    window.speechSynthesis.speak(utterance);
  }
}

// ─── Section Navigation ─────────────────────────────────────────────────────
function showSection(id) {
  sections.forEach((s) => s.classList.remove("active"));
  const target = document.getElementById(id);
  if (target) target.classList.add("active");
  state.currentSection = id;
}

// ─── Webcam ─────────────────────────────────────────────────────────────────
async function startWebcam() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1280, height: 720, facingMode: "user" },
    });
    
    // Assign stream to both videos
    video.srcObject = state.stream;
    if (setupVideo) setupVideo.srcObject = state.stream;
    
    await new Promise((r) => (video.onloadedmetadata = r));
    video.play();
    if (setupVideo) setupVideo.play();

    // Match canvas size to video
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    if (setupCanvas) {
      setupCanvas.width = video.videoWidth;
      setupCanvas.height = video.videoHeight;
    }
    if (guideCanvas) {
      guideCanvas.width = video.videoWidth;
      guideCanvas.height = video.videoHeight;
    }

    startDetectionLoop();
  } catch (err) {
    console.error("Camera error:", err);
    alert("ไม่สามารถเข้าถึงกล้องได้ กรุณาอนุญาตการใช้งานกล้อง");
  }
}

function stopWebcam() {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  if (state.animationFrameId) {
    cancelAnimationFrame(state.animationFrameId);
    state.animationFrameId = null;
  }
}

// ─── Detection Loop ─────────────────────────────────────────────────────────
let lastDetectionTime = 0;

function startDetectionLoop() {
  const loop = () => {
    state.animationFrameId = requestAnimationFrame(loop);

    if (!video.videoWidth || video.readyState < 2) return;

    const now = performance.now();
    // Throttle to ~30 fps
    if (now - lastDetectionTime < 33) return;
    lastDetectionTime = now;

    let detection = null;
    try {
      detection = state.handLandmarker.detectForVideo(video, now);
    } catch {
      return;
    }

    // Clear canvases
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (setupCtx) setupCtx.clearRect(0, 0, setupCanvas.width, setupCanvas.height);

    if (detection && detection.landmarks && detection.landmarks.length > 0) {
      // Handle hand detection indicators in setup screen
      if (state.currentSection === "camera-setup") {
        const leftLandmarks = getLandmarksForHand(detection, "left");
        const rightLandmarks = getLandmarksForHand(detection, "right");
        
        const hasLeft = leftLandmarks !== null;
        const hasRight = rightLandmarks !== null;

        if (leftLandmarks) {
          drawHandLandmarks(leftLandmarks, setupCtx, setupCanvas);
        }
        if (rightLandmarks) {
          drawHandLandmarks(rightLandmarks, setupCtx, setupCanvas);
        }
        
        const indLeft = $("#ind-left");
        const indRight = $("#ind-right");
        if (indLeft) indLeft.classList.toggle("detected", hasLeft);
        if (indRight) indRight.classList.toggle("detected", hasRight);
        
        if (!state.setupComplete) {
          if (hasLeft && hasRight) {
            if (state.handsUpStartTime === 0) {
              state.handsUpStartTime = now;
              speak("เยี่ยมมากครับ ยกค้างไว้สักครู่");
            } else {
              const elapsed = now - state.handsUpStartTime;
              if (elapsed > 2000) {
                state.setupComplete = true;
                if (readyBtn) readyBtn.textContent = "🚀 กำลังเริ่มทดสอบ...";
                setTimeout(() => runAllTests(), 500);
              } else {
                if (readyBtn) {
                  readyBtn.disabled = false;
                  readyBtn.textContent = `⏳ เริ่มอัตโนมัติใน ${(2 - elapsed/1000).toFixed(1)} วิ...`;
                }
              }
            }
          } else {
            state.handsUpStartTime = 0;
            if (readyBtn) {
              readyBtn.disabled = true;
              readyBtn.textContent = "🙌 ยกมือทั้งสองข้างค้างไว้เพื่อเริ่ม";
            }
          }
        }
      } else {
        // Draw all detected hands in test area
        for (let i = 0; i < detection.landmarks.length; i++) {
          drawHandLandmarks(detection.landmarks[i], ctx, canvas);
        }
      }

      // If a test is running, process the relevant hand
      if (state.testRunning) {
        processTestFrame(detection, now);
      }
    }

    // Timer update during tests
    if (state.testRunning) {
      const elapsed = now - state.testStartTime;
      const remaining = Math.max(0, (TEST_DURATION_MS - elapsed) / 1000);
      if (timerDisplay) timerDisplay.textContent = remaining.toFixed(1) + "s";
    }
  };

  loop();
}

// ─── Hand Landmark Drawing ──────────────────────────────────────────────────
function drawHandLandmarks(landmarks, targetCtx = ctx, targetCanvas = canvas) {
  const w = targetCanvas.width;
  const h = targetCanvas.height;

  // Draw connections
  targetCtx.strokeStyle = "rgba(0, 229, 255, 0.8)";
  targetCtx.lineWidth = 4;
  for (const [a, b] of HAND_CONNECTIONS) {
    targetCtx.beginPath();
    targetCtx.moveTo(landmarks[a].x * w, landmarks[a].y * h);
    targetCtx.lineTo(landmarks[b].x * w, landmarks[b].y * h);
    targetCtx.stroke();
  }

  // Draw landmark dots
  targetCtx.fillStyle = "rgba(0, 229, 255, 1)";
  for (const lm of landmarks) {
    targetCtx.beginPath();
    targetCtx.arc(lm.x * w, lm.y * h, 6, 0, Math.PI * 2);
    targetCtx.fill();
  }
}

// ─── Utility: find landmarks for the desired hand ───────────────────────────
/**
 * Get landmarks for the desired hand ('left' or 'right').
 */
// Helper to calculate hand size/scale (palm length from wrist to middle knuckle)
function getHandScale(landmarks) {
  if (!landmarks || landmarks.length < 10) return 0.1;
  const wrist = landmarks[0];
  const middleKnuckle = landmarks[9];
  return Math.hypot(wrist.x - middleKnuckle.x, wrist.y - middleKnuckle.y);
}

/**
 * Get landmarks for the desired hand ('left' or 'right').
 * Robustly filters out background hands (taking top 2 largest) and handles back-of-hand flips.
 */
function getLandmarksForHand(detection, desiredHand) {
  if (!detection || !detection.landmarks || detection.landmarks.length === 0) return null;

  // 1. Gather all detected hands with their features
  const detectedHands = [];
  for (let i = 0; i < detection.landmarks.length; i++) {
    const landmarks = detection.landmarks[i];
    const mpLabel = detection.handedness[i][0]?.categoryName; // 'Left' or 'Right'
    const mpHand = mpLabel ? mpLabel.toLowerCase() : null;
    const wrist = landmarks[0];
    const scale = getHandScale(landmarks);
    detectedHands.push({ landmarks, mpHand, x: wrist.x, scale });
  }

  // 2. Sort by scale descending and keep only the top 2 largest hands (the user's hands)
  detectedHands.sort((a, b) => b.scale - a.scale);
  const userHands = detectedHands.slice(0, 2);

  if (userHands.length === 0) return null;

  // 3. Classify each of the user's hands as 'left' or 'right'
  if (userHands.length === 2) {
    // If both hands are in the frame, the one on the left of the image (smaller raw x) is the user's Right hand,
    // and the one on the right of the image (larger raw x) is the user's Left hand.
    const sortedByX = [...userHands].sort((a, b) => a.x - b.x);
    const rightHand = sortedByX[0];
    const leftHand = sortedByX[1];

    if (desiredHand === "right") return rightHand.landmarks;
    if (desiredHand === "left") return leftHand.landmarks;
  } else {
    // Only 1 user hand is in the frame
    const hand = userHands[0];
    
    // Position-based classification:
    // Raw x < 0.42 is on the camera's left (user's right)
    // Raw x > 0.58 is on the camera's right (user's left)
    let classifiedAs = null;
    if (hand.x < 0.42) {
      classifiedAs = "right";
    } else if (hand.x > 0.58) {
      classifiedAs = "left";
    } else {
      // In the middle zone, if we are running a test, default to the active test hand
      // so that turning the hand over (which might flip the MediaPipe label) doesn't stop tracking.
      if (state.testRunning) {
        classifiedAs = state.currentHand;
      } else {
        classifiedAs = hand.mpHand || state.currentHand || "right";
      }
    }

    if (classifiedAs === desiredHand) {
      return hand.landmarks;
    }
  }

  return null;
}

// ─── Countdown ──────────────────────────────────────────────────────────────
function showCountdown() {
  return new Promise((resolve) => {
    if (!countdownOverlay || !countdownNum) { resolve(); return; }
    countdownOverlay.classList.add("active");
    let count = COUNTDOWN_SECONDS;
    countdownNum.textContent = count;

    const interval = setInterval(() => {
      count--;
      if (count <= 0) {
        clearInterval(interval);
        countdownOverlay.classList.remove("active");
        resolve();
      } else {
        countdownNum.textContent = count;
      }
    }, 1_000);
  });
}

// ─── Test Processing (frame-by-frame) ───────────────────────────────────────
function processTestFrame(detection, now) {
  const landmarks = getLandmarksForHand(detection, state.currentHand);
  if (!landmarks) return;

  switch (state.currentTest) {
    case 0: processFingerTapping(landmarks, now); break;
    case 1: processTargetTouch(landmarks, now);   break;
    case 2: processOpenClose(landmarks, now);     break;
  }
}

// ────────────────────────────────────────────────────────────────────────────
// TEST 1: Finger Tapping
// ────────────────────────────────────────────────────────────────────────────
function initTapState() {
  state.tapState = {
    tapCount: 0,
    lastState: "open",          // 'open' | 'closed'
    intervals: [],              // ms between taps
    lastTapTime: null,
    amplitudes: [],             // track max distance between fingers
    currentMaxAmp: 0,
  };
}

function processFingerTapping(landmarks, now) {
  const ts = state.tapState;
  if (!ts) return;

  const handScale = getHandScale(landmarks) || 0.1;
  const thumb = landmarks[4];
  const index = landmarks[8];
  const dist = Math.hypot(thumb.x - index.x, thumb.y - index.y);
  const relDist = dist / handScale;

  // Track max amplitude during the open phase (relative to hand scale)
  if (relDist > ts.currentMaxAmp) {
    ts.currentMaxAmp = relDist;
  }

  // Tapping logic: tap is when thumb and index are close (relative thresholds)
  const TAP_DOWN_REL = 0.35;
  const TAP_UP_REL = 0.55;

  if (ts.lastState === "open" && relDist < TAP_DOWN_REL) {
    ts.lastState = "closed";
    if (ts.currentMaxAmp > 0) {
      ts.amplitudes.push(ts.currentMaxAmp);
    }
  } else if (ts.lastState === "closed" && relDist > TAP_UP_REL) {
    ts.lastState = "open";
    ts.tapCount++;
    ts.currentMaxAmp = relDist; // reset max amp tracking for next cycle

    if (ts.lastTapTime !== null) {
      ts.intervals.push(now - ts.lastTapTime);
    }
    ts.lastTapTime = now;
  }

  if (metricValue) metricValue.textContent = ts.tapCount;
}

function extractTappingResults() {
  const ts = state.tapState;
  if (!ts) return defaultTappingResults();

  const elapsedSec = TEST_DURATION_MS / 1000;
  const tapFrequency = ts.tapCount / elapsedSec;

  // Amplitude analysis (fatigue/bradykinesia indicator)
  let avgAmplitude = 0;
  let amplitudeDecremental = 0;
  if (ts.amplitudes.length > 0) {
    avgAmplitude = ts.amplitudes.reduce((a, b) => a + b, 0) / ts.amplitudes.length;
    // Check if amplitude drops over time (comparing first half vs second half)
    if (ts.amplitudes.length >= 4) {
      const half = Math.floor(ts.amplitudes.length / 2);
      const firstHalf = ts.amplitudes.slice(0, half).reduce((a, b) => a + b) / half;
      const secondHalf = ts.amplitudes.slice(half).reduce((a, b) => a + b) / (ts.amplitudes.length - half);
      amplitudeDecremental = Math.max(0, firstHalf - secondHalf);
    }
  }

  // Tap consistency = 1 - CV of intervals
  let tapConsistency = 0;
  if (ts.intervals.length > 1) {
    const mean = ts.intervals.reduce((a, b) => a + b, 0) / ts.intervals.length;
    const variance =
      ts.intervals.reduce((s, v) => s + (v - mean) ** 2, 0) / ts.intervals.length;
    const std = Math.sqrt(variance);
    const cv = mean > 0 ? std / mean : 0;
    tapConsistency = Math.max(0, 1 - cv);
  } else if (ts.intervals.length === 1) {
    tapConsistency = 1; // single interval → perfectly consistent
  }

  return { tapFrequency, avgAmplitude, tapConsistency, tapCount: ts.tapCount, amplitudeDecremental };
}

function defaultTappingResults() {
  return { tapFrequency: 0, avgAmplitude: 0, tapConsistency: 0, tapCount: 0, amplitudeDecremental: 0 };
}

// ────────────────────────────────────────────────────────────────────────────
// TEST 2: Target Touch
// ────────────────────────────────────────────────────────────────────────────
function initTargetState() {
  state.targetState = {
    hitCount: 0,
    errors: [],           // distance from target centre at moment of hit
    reactionTimes: [],    // ms from target appearance to hit
    targetPos: { x: 0.5, y: 0.5 },
    targetShownAt: performance.now(),
    hitCooldown: false,
  };
  placeNewTarget();
  showTargetDot(true);
}

const TARGET_REGIONS = [
  { x: 0.25, y: 0.25 }, // Top-Left
  { x: 0.75, y: 0.25 }, // Top-Right
  { x: 0.25, y: 0.75 }, // Bottom-Left
  { x: 0.75, y: 0.75 }, // Bottom-Right
  { x: 0.5, y: 0.25 },  // Top-Center
  { x: 0.5, y: 0.75 }   // Bottom-Center
];

function placeNewTarget() {
  const ts = state.targetState;
  
  // Pick a random region different from the current one
  let newRegion;
  do {
    newRegion = TARGET_REGIONS[Math.floor(Math.random() * TARGET_REGIONS.length)];
  } while (ts.targetPos.x === newRegion.x && ts.targetPos.y === newRegion.y);
  
  ts.targetPos = newRegion;
  ts.targetShownAt = performance.now();

  if (targetDot) {
    targetDot.style.left = (1 - ts.targetPos.x) * 100 + "%";
    targetDot.style.top = ts.targetPos.y * 100 + "%";
  }
}

function showTargetDot(visible) {
  if (targetDot) {
    if (visible) {
      targetDot.classList.remove("hidden");
      targetDot.style.display = "block";
    } else {
      targetDot.classList.add("hidden");
      targetDot.style.display = "none";
    }
  }
}

function processTargetTouch(landmarks, now) {
  const ts = state.targetState;
  if (!ts || ts.hitCooldown) return;

  const index = landmarks[8];
  const dx = index.x - ts.targetPos.x;
  const dy = index.y - ts.targetPos.y;
  
  // Increased hit radius for large rectangular targets
  // Since boxes are large, we allow a hit if it's within 0.15 normalized distance (15% of screen)
  if (Math.abs(dx) < 0.15 && Math.abs(dy) < 0.15) {
    ts.hitCount++;
    ts.errors.push(Math.hypot(dx, dy));
    ts.reactionTimes.push(now - ts.targetShownAt);

    // Brief cooldown to prevent double-counting
    ts.hitCooldown = true;
    setTimeout(() => {
      if (state.targetState) state.targetState.hitCooldown = false;
    }, 200);

    placeNewTarget();
  }

  if (metricValue) metricValue.textContent = ts.hitCount;
}

function extractTargetResults() {
  const ts = state.targetState;
  if (!ts) return defaultTargetResults();

  const hitCount = ts.hitCount;
  const avgError =
    ts.errors.length > 0
      ? ts.errors.reduce((a, b) => a + b, 0) / ts.errors.length
      : 0;
  const avgReactionTime =
    ts.reactionTimes.length > 0
      ? ts.reactionTimes.reduce((a, b) => a + b, 0) / ts.reactionTimes.length
      : 0;

  // Error consistency (CV of errors)
  let errorConsistency = 0;
  if (ts.errors.length > 1) {
    const mean = avgError;
    const variance =
      ts.errors.reduce((s, v) => s + (v - mean) ** 2, 0) / ts.errors.length;
    errorConsistency = mean > 0 ? Math.sqrt(variance) / mean : 0;
  }

  // Consistency = 1 - CV of reaction times
  let consistency = 0;
  if (ts.reactionTimes.length > 1) {
    const mean = avgReactionTime;
    const variance =
      ts.reactionTimes.reduce((s, v) => s + (v - mean) ** 2, 0) /
      ts.reactionTimes.length;
    const cv = mean > 0 ? Math.sqrt(variance) / mean : 0;
    consistency = Math.max(0, 1 - cv);
  } else if (ts.reactionTimes.length === 1) {
    consistency = 1;
  }

  return { hitCount, avgError, avgReactionTime, consistency, errorConsistency };
}

function defaultTargetResults() {
  return { hitCount: 0, avgError: 0, avgReactionTime: 0, consistency: 0, errorConsistency: 0 };
}

// ────────────────────────────────────────────────────────────────────────────
// TEST 3: Hand Open/Close (กำ-แบมือ)
// ────────────────────────────────────────────────────────────────────────────
function initOpenCloseState() {
  state.openCloseState = {
    cycleCount: 0,
    lastState: "open", // 'open' | 'closed'
    amplitudes: []
  };
}

function processOpenClose(landmarks, now) {
  const os = state.openCloseState;
  if (!os) return;

  const handScale = getHandScale(landmarks) || 0.1;
  const wrist = landmarks[0];
  const tips = [landmarks[8], landmarks[12], landmarks[16], landmarks[20]]; // index, middle, ring, pinky
  
  // Calculate average distance from wrist to fingertips
  let totalDist = 0;
  for (const tip of tips) {
    totalDist += Math.hypot(tip.x - wrist.x, tip.y - wrist.y);
  }
  const avgDist = totalDist / tips.length;
  const relAvgDist = avgDist / handScale;
  
  // Define thresholds based on relative distance to hand scale
  const CLOSE_REL_THRESHOLD = 1.30;
  const OPEN_REL_THRESHOLD = 1.70;

  if (os.lastState === "open" && relAvgDist < CLOSE_REL_THRESHOLD) {
    os.lastState = "closed";
  } else if (os.lastState === "closed" && relAvgDist > OPEN_REL_THRESHOLD) {
    os.lastState = "open";
    os.cycleCount++;
    os.amplitudes.push(relAvgDist);
  }

  if (metricValue) metricValue.textContent = os.cycleCount;
}

function extractOpenCloseResults() {
  const os = state.openCloseState;
  if (!os) return defaultOpenCloseResults();

  const cycleCount = os.cycleCount;
  const avgOpenAmp = os.amplitudes.length > 0 ? os.amplitudes.reduce((a, b) => a + b, 0) / os.amplitudes.length : 0;
  
  // Normalize amplitude quality (relative amplitude >1.9 is very good)
  const motionQuality = Math.min(1, avgOpenAmp / 1.90);

  return { cycleCount, motionQuality };
}

function defaultOpenCloseResults() {
  return { cycleCount: 0, motionQuality: 0 };
}

// ─── Test Runner ────────────────────────────────────────────────────────────
const TEST_META = [
  {
    title: "🖐️ ทดสอบที่ 1: การเคาะนิ้ว",
    instruction: "แตะนิ้วโป้งกับนิ้วชี้ซ้ำ ๆ ให้เร็วที่สุด",
    voice: "ทดสอบที่ 1 การเคาะนิ้ว โปรดแตะนิ้วโป้งกับนิ้วชี้ซ้ำๆ ให้เร็วที่สุด",
    metricLabel: "จำนวนแตะ",
    demo: "🤏 ↔️ 🖐️",
    init: initTapState,
    extract: extractTappingResults,
    key: "tapping",
  },
  {
    title: "🎯 ทดสอบที่ 2: แตะเป้าหมาย",
    instruction: "แตะพื้นที่กล่องสีฟ้าให้เร็วที่สุด",
    voice: "ทดสอบที่ 2 แตะเป้าหมาย โปรดยกมือแตะกล่องสีฟ้าให้เร็วที่สุด",
    metricLabel: "จำนวนแตะโดน",
    demo: "🎯 👈",
    init: initTargetState,
    extract: extractTargetResults,
    key: "target",
  },
  {
    title: "✊ ทดสอบที่ 3: กำและแบมือ",
    instruction: "กำมือและแบมือสลับกันให้กว้างและเร็วที่สุด",
    voice: "ทดสอบที่ 3 กำและแบมือ โปรดกำมือและแบมือสลับกันให้กว้างและเร็วที่สุด",
    metricLabel: "จำนวนครั้ง",
    demo: "✊ ↔️ 🖐️",
    init: initOpenCloseState,
    extract: extractOpenCloseResults,
    key: "openclose",
  },
];

async function runTest(testNumber, hand) {
  state.currentTest = testNumber;
  state.currentHand = hand;

  const meta = TEST_META[testNumber];

  // Update UI
  if (testTitle) testTitle.textContent = meta.title;
  if (testInstruction) testInstruction.textContent = meta.instruction;
  if (metricLabel) metricLabel.textContent = meta.metricLabel;
  if (metricValue) metricValue.textContent = "0";
  if (timerDisplay) timerDisplay.textContent = "8.0s";
  
  const statusText = $("#status-text");
  if (statusText) statusText.textContent = "กำลังทดสอบ...";

  if (handIndicator) {
    handIndicator.textContent = hand === "right" ? "✋ มือขวา" : "🤚 มือซ้าย";
  }

  const liveMetric = $("#live-metric");
  if (liveMetric) liveMetric.classList.remove("hidden");

  // Show / hide guide canvas and target
  showTargetDot(false);
  if (guideCanvas) {
    if (testNumber === 2) {
      guideCanvas.classList.remove("hidden");
      guideCanvas.style.display = "block";
      const gctx = guideCanvas.getContext("2d");
      gctx.clearRect(0, 0, guideCanvas.width, guideCanvas.height);
    } else {
      guideCanvas.classList.add("hidden");
      guideCanvas.style.display = "none";
    }
  }

  // Initialise test state
  meta.init();

  // Show Demo Animation before countdown
  const demoOverlay = $("#demo-overlay");
  const demoText = $("#demo-text");
  if (demoOverlay && demoText) {
    demoText.textContent = meta.demo;
    demoOverlay.classList.remove("hidden");
    demoOverlay.style.display = "flex";
  }

  // Speak instruction and countdown
  speak(meta.voice + ". สาม... สอง... หนึ่ง... เริ่ม!");
  await showCountdown();

  // Hide Demo
  if (demoOverlay) {
    demoOverlay.classList.add("hidden");
    demoOverlay.style.display = "none";
  }

  // Start test
  state.testRunning = true;
  state.testStartTime = performance.now();

  // Wait for duration
  await sleep(TEST_DURATION_MS);

  // End test
  state.testRunning = false;
  showTargetDot(false);
  
  if (liveMetric) liveMetric.classList.add("hidden");
  
  if (statusText) statusText.textContent = "เสร็จสิ้น";

  // Extract results
  const results = meta.extract();
  state.results[hand][meta.key] = results;

  // Update overall progress (6 sub-tests total)
  const completedSubTests =
    testNumber * 2 + (hand === "left" ? 2 : 1);
  if (progressFill) {
    progressFill.style.width = (completedSubTests / (NUM_TESTS * 2)) * 100 + "%";
  }
}

async function showSwitchPrompt(title, desc, voiceMsg) {
  if (switchTitle) switchTitle.textContent = title;
  if (switchDesc) switchDesc.textContent = desc;
  if (switchBtn) switchBtn.style.display = "none"; // Hide button for auto-advance
  
  showSection("switch-prompt");
  if (voiceMsg) speak(voiceMsg);

  // Auto advance after 4.5 seconds
  await sleep(4500);
}

async function runAllTests() {
  speak("กำลังเริ่มการทดสอบ กรุณายกมือขวาขึ้นมาครับ");
  showSection("test-area");

  for (let t = 0; t < NUM_TESTS; t++) {
    // --- Right hand ---
    showSection("test-area");
    await runTest(t, "right");

    // --- Switch to left hand ---
    await showSwitchPrompt(
      "🔄 สลับมือ",
      `ทำทดสอบที่ ${t + 1} อีกครั้งด้วยมือซ้าย`,
      "สลับมือครับ โปรดใช้มือซ้ายสำหรับการทดสอบนี้"
    );

    // --- Left hand ---
    showSection("test-area");
    await runTest(t, "left");

    // --- Switch to next test (unless last) ---
    if (t < NUM_TESTS - 1) {
      await showSwitchPrompt(
        "✅ ทดสอบที่ " + (t + 1) + " เสร็จแล้ว",
        `เตรียมตัวสำหรับทดสอบที่ ${t + 2}`,
        "เยี่ยมมากครับ เตรียมตัวสำหรับทดสอบต่อไป"
      );
    }
  }

  // All tests complete → compute scores and show results
  speak("การทดสอบเสร็จสมบูรณ์ ระบบกำลังประมวลผลครับ");
  computeScores();
  renderDashboard();
  showSection("results");
}

// ─── Scoring ────────────────────────────────────────────────────────────────
function computeScores() {
  for (const hand of ["left", "right"]) {
    const tap = state.results[hand].tapping || defaultTappingResults();
    const tgt = state.results[hand].target || defaultTargetResults();
    const oc  = state.results[hand].openclose || defaultOpenCloseResults();

    const speedScore = clamp(
      (tap.tapFrequency / 4) * 40 +
        (oc.cycleCount / 8) * 30 +
        (tgt.hitCount / 10) * 30,
      0,
      100
    );

    const accuracyScore = clamp(
      (1 - Math.min(tgt.avgError, 0.15) / 0.15) * 45 +
        tap.tapConsistency * 30 +
        (1 - Math.min(tgt.errorConsistency, 0.05) / 0.05) * 25,
      0,
      100
    );

    // Calculate quality using relative metrics
    const relTapAmp = Math.min(1, tap.avgAmplitude / 1.1); // 1.1 is nominal max relative tap amplitude
    const relTapDecrement = Math.min(1, tap.amplitudeDecremental / 0.3); // 0.3 is maximum relative decrement
    const fatigueScore = (1 - relTapDecrement) * 20;

    const qualityScore = clamp(
      (relTapAmp * 40) + 
      (oc.motionQuality * 40) + 
      fatigueScore,
      0,
      100
    );

    const overallScore =
      speedScore * 0.3 + accuracyScore * 0.35 + qualityScore * 0.35;

    state.scores[hand] = {
      speed: safeNum(speedScore),
      accuracy: safeNum(accuracyScore),
      quality: safeNum(qualityScore),
      overall: safeNum(overallScore),
    };
  }
}

// ─── Asymmetry Index & Classification ───────────────────────────────────────
function computeAsymmetry() {
  const R = state.scores.right?.overall ?? 0;
  const L = state.scores.left?.overall ?? 0;
  const sum = R + L;
  if (sum === 0) return 0;
  return (Math.abs(R - L) / sum) * 100;
}

function classifyAsymmetry(ai) {
  if (ai < 10)
    return {
      level: "good",
      badge: "✅ สมดุลดี",
      text: "ทั้งสองมือทำงานได้ใกล้เคียงกัน ไม่พบสัญญาณของ Learned Non-Use",
      color: "#00e676",
    };
  if (ai < 20)
    return {
      level: "normal",
      badge: "👍 ถนัดข้างเดียว",
      text: "มีความถนัดข้างเดียวตามธรรมชาติ ซึ่งถือว่าปกติสำหรับคนทั่วไป",
      color: "#00e5ff",
    };
  if (ai < 35)
    return {
      level: "warning",
      badge: "⚠️ ควรเฝ้าระวัง",
      text: "พบความแตกต่างที่มากกว่าปกติระหว่างสองมือ ควรติดตามเพิ่มเติม",
      color: "#ffc107",
    };
  return {
    level: "danger",
    badge: "🚨 สงสัย Learned Non-Use",
    text: "พบความแตกต่างอย่างมีนัยสำคัญ แนะนำให้พบนักกายภาพบำบัดเพื่อประเมินเพิ่มเติม",
    color: "#ff5252",
  };
}

// ─── Dashboard Rendering ────────────────────────────────────────────────────
let radarChart = null;
let barChart = null;

function renderDashboard() {
  const L = state.scores.left || { speed: 0, accuracy: 0, quality: 0, overall: 0 };
  const R = state.scores.right || { speed: 0, accuracy: 0, quality: 0, overall: 0 };
  const AI = safeNum(computeAsymmetry());
  const classification = classifyAsymmetry(AI);

  // ── Radar Chart ──
  renderRadarChart(L, R);

  // ── Bar Chart ──
  renderBarChart(L, R);

  // ── Asymmetry Gauge (SVG arc) ──
  renderAsymmetryGauge(AI, classification);

  // ── Score Table ──
  setText("#speed-l", L.speed.toFixed(1));
  setText("#speed-r", R.speed.toFixed(1));
  setText("#acc-l", L.accuracy.toFixed(1));
  setText("#acc-r", R.accuracy.toFixed(1));
  setText("#qual-l", L.quality.toFixed(1));
  setText("#qual-r", R.quality.toFixed(1));
  setText("#total-l", L.overall.toFixed(1));
  setText("#total-r", R.overall.toFixed(1));

  // ── Recommendations ──
  renderRecommendations(L, R, AI, classification);
}

function renderRadarChart(L, R) {
  const canvasEl = document.getElementById("radar-chart");
  if (!canvasEl) return;

  if (radarChart) radarChart.destroy();

  radarChart = new Chart(canvasEl, {
    type: "radar",
    data: {
      labels: ["ความเร็ว", "ความแม่นยำ", "คุณภาพ"],
      datasets: [
        {
          label: "มือซ้าย",
          data: [L.speed, L.accuracy, L.quality],
          backgroundColor: "rgba(124, 77, 255, 0.3)",
          borderColor: "#b388ff",
          borderWidth: 2,
          pointBackgroundColor: "#b388ff",
        },
        {
          label: "มือขวา",
          data: [R.speed, R.accuracy, R.quality],
          backgroundColor: "rgba(0, 229, 255, 0.3)",
          borderColor: "#00e5ff",
          borderWidth: 2,
          pointBackgroundColor: "#00e5ff",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        r: {
          beginAtZero: true,
          max: 100,
          ticks: { color: "#aaa", backdropColor: "transparent", stepSize: 20 },
          grid: { color: "rgba(255,255,255,0.1)" },
          angleLines: { color: "rgba(255,255,255,0.1)" },
          pointLabels: { color: "#e0e0e0", font: { size: 13 } },
        },
      },
      plugins: {
        legend: {
          labels: { color: "#e0e0e0", font: { size: 12 } },
        },
      },
    },
  });
}

function renderBarChart(L, R) {
  const canvasEl = document.getElementById("bar-chart");
  if (!canvasEl) return;

  if (barChart) barChart.destroy();

  barChart = new Chart(canvasEl, {
    type: "bar",
    data: {
      labels: ["ความเร็ว", "ความแม่นยำ", "คุณภาพ", "รวม"],
      datasets: [
        {
          label: "มือซ้าย",
          data: [L.speed, L.accuracy, L.quality, L.overall],
          backgroundColor: "rgba(124, 77, 255, 0.6)",
          borderColor: "#b388ff",
          borderWidth: 1,
          borderRadius: 6,
        },
        {
          label: "มือขวา",
          data: [R.speed, R.accuracy, R.quality, R.overall],
          backgroundColor: "rgba(0, 229, 255, 0.6)",
          borderColor: "#00e5ff",
          borderWidth: 1,
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          beginAtZero: true,
          max: 100,
          ticks: { color: "#aaa" },
          grid: { color: "rgba(255,255,255,0.06)" },
        },
        x: {
          ticks: { color: "#e0e0e0" },
          grid: { display: false },
        },
      },
      plugins: {
        legend: {
          labels: { color: "#e0e0e0", font: { size: 12 } },
        },
      },
    },
  });
}

function renderAsymmetryGauge(AI, classification) {
  const circumference = 2 * Math.PI * 52; // ≈ 326.7

  const arc = document.getElementById("ai-arc");
  if (arc) {
    arc.setAttribute(
      "stroke-dasharray",
      `${(AI / 100) * circumference} ${circumference}`
    );
    arc.setAttribute("stroke", classification.color);
  }

  setText("#ai-value", Math.round(AI) + "%");
  setText("#ai-label", classification.badge);

  // Classification badge + text
  const badgeEl = document.getElementById("class-badge");
  if (badgeEl) {
    badgeEl.textContent = classification.badge;
    badgeEl.style.color = classification.color;
  }

  const textEl = document.getElementById("class-text");
  if (textEl) textEl.textContent = classification.text;
}

function renderRecommendations(L, R, AI, classification) {
  const list = document.getElementById("reco-list");
  if (!list) return;
  list.innerHTML = "";

  const recos = [];

  // Determine which hand is weaker
  const weakHand = L.overall < R.overall ? "ซ้าย" : "ขวา";

  if (Math.min(L.quality, R.quality) < 50) {
    recos.push(
      "แนะนำฝึกการเคลื่อนไหวนิ้วมือด้วยการบีบลูกบอลนุ่ม วันละ 10 นาที"
    );
  }

  if (Math.abs(L.speed - R.speed) > 20) {
    recos.push(
      `ควรฝึกความเร็วของมือข้าง${weakHand}ด้วยการแตะนิ้วสลับ`
    );
  }

  if (AI > 30) {
    recos.push(
      "ควรปรึกษานักกายภาพบำบัดเพื่อประเมินภาวะ Learned Non-Use เพิ่มเติม"
    );
  }

  if (Math.min(L.accuracy, R.accuracy) < 50) {
    recos.push(
      "ฝึกความแม่นยำด้วยการหยิบจับวัตถุขนาดเล็ก เช่น เม็ดถั่ว หรือลูกปัด"
    );
  }

  if (Math.abs(L.accuracy - R.accuracy) > 20) {
    recos.push(
      `ฝึกความแม่นยำของมือข้าง${weakHand}เพิ่มเติมด้วยการวาดรูปหรือระบายสี`
    );
  }

  // Always add periodic assessment recommendation
  recos.push("ควรทำการประเมินซ้ำทุก 1-2 สัปดาห์เพื่อติดตามพัฒนาการ");

  for (const r of recos) {
    const li = document.createElement("li");
    li.textContent = r;
    list.appendChild(li);
  }
}

// ─── Event Listeners ────────────────────────────────────────────────────────
function bindEvents() {
  // Start button → Camera Setup
  if (startBtn) {
    startBtn.addEventListener("click", async () => {
      showSection("camera-setup");
      await startWebcam();
    });
  }

  // Ready button → Begin Tests
  if (readyBtn) {
    readyBtn.addEventListener("click", () => {
      if (!state.setupComplete) {
        state.setupComplete = true;
        runAllTests();
      }
    });
  }

  // Restart button → Landing
  if (restartBtn) {
    restartBtn.addEventListener("click", () => {
      resetState();
      showSection("landing");
    });
  }

  // Export button
  if (exportBtn) {
    exportBtn.addEventListener("click", () => {
      exportResults();
    });
  }
}

function resetState() {
  state.currentTest = 0;
  state.currentHand = "right";
  state.testRunning = false;
  state.results = {
    left:  { tapping: null, target: null, openclose: null },
    right: { tapping: null, target: null, openclose: null },
  };
  state.scores = { left: null, right: null };
  state.tapState = null;
  state.targetState = null;
  state.openCloseState = null;
  state.handsUpStartTime = 0;
  state.setupComplete = false;

  if (progressFill) progressFill.style.width = "0%";
  if (timerDisplay) timerDisplay.textContent = "8.0s";

  // Destroy charts
  if (radarChart) { radarChart.destroy(); radarChart = null; }
  if (barChart) { barChart.destroy(); barChart = null; }
}

function exportResults() {
  const L = state.scores.left || { speed: 0, accuracy: 0, quality: 0, overall: 0 };
  const R = state.scores.right || { speed: 0, accuracy: 0, quality: 0, overall: 0 };
  const AI = safeNum(computeAsymmetry());
  const classification = classifyAsymmetry(AI);

  const report = `
══════════════════════════════════════════
    HandMirror AI — รายงานผลการประเมิน
══════════════════════════════════════════
วันที่: ${new Date().toLocaleDateString("th-TH")}
เวลา:  ${new Date().toLocaleTimeString("th-TH")}

────── คะแนนมือขวา ──────
ความเร็ว:      ${R.speed.toFixed(1)} / 100
ความแม่นยำ:   ${R.accuracy.toFixed(1)} / 100
คุณภาพ:       ${R.quality.toFixed(1)} / 100
รวม:          ${R.overall.toFixed(1)} / 100

────── คะแนนมือซ้าย ──────
ความเร็ว:      ${L.speed.toFixed(1)} / 100
ความแม่นยำ:   ${L.accuracy.toFixed(1)} / 100
คุณภาพ:       ${L.quality.toFixed(1)} / 100
รวม:          ${L.overall.toFixed(1)} / 100

────── ดัชนีอสมมาตร ──────
AI: ${AI.toFixed(1)}%
ผล: ${classification.badge}
${classification.text}
══════════════════════════════════════════
  `.trim();

  // Try clipboard, fall back to alert
  if (navigator.clipboard) {
    navigator.clipboard.writeText(report).then(() => {
      alert("คัดลอกรายงานไปยังคลิปบอร์ดแล้ว ✅");
    }).catch(() => {
      alert(report);
    });
  } else {
    alert(report);
  }
}

// ─── Helpers ────────────────────────────────────────────────────────────────
function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function safeNum(val) {
  return Number.isFinite(val) ? val : 0;
}

function setText(selector, text) {
  const el = document.querySelector(selector);
  if (el) el.textContent = text;
}

// ─── Bootstrap ──────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  bindEvents();
  initMediaPipe();
});
