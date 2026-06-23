import { useEffect, useMemo, useRef, useState } from "react";
import Chart from "chart.js/auto";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  Camera,
  CheckCircle2,
  ClipboardCheck,
  Download,
  Gauge,
  Hand,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Target,
  Timer,
} from "lucide-react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";

const TEST_DURATION_MS = 8000;
const COUNTDOWN_SECONDS = 3;
const AUTO_START_HOLD_MS = 3000;
const TOTAL_SUB_TESTS = 6;

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task";
const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";

const HAND_CONNECTIONS = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [5, 6],
  [6, 7],
  [7, 8],
  [9, 10],
  [10, 11],
  [11, 12],
  [13, 14],
  [14, 15],
  [15, 16],
  [17, 18],
  [18, 19],
  [19, 20],
  [0, 5],
  [0, 9],
  [0, 13],
  [0, 17],
  [5, 9],
  [9, 13],
  [13, 17],
];

const TARGET_REGIONS = [
  { x: 0.25, y: 0.25 },
  { x: 0.75, y: 0.25 },
  { x: 0.25, y: 0.75 },
  { x: 0.75, y: 0.75 },
  { x: 0.5, y: 0.25 },
  { x: 0.5, y: 0.75 },
];

const TESTS = [
  {
    key: "tapping",
    title: "การเคาะนิ้ว",
    instruction: "แตะนิ้วโป้งกับนิ้วชี้ซ้ำ ๆ ให้เร็วที่สุด",
    voice: "ทดสอบที่หนึ่ง การเคาะนิ้ว โปรดแตะนิ้วโป้งกับนิ้วชี้ซ้ำ ๆ ให้เร็วที่สุด",
    metricLabel: "จำนวนแตะ",
    demo: "นิ้วโป้ง แตะ นิ้วชี้",
  },
  {
    key: "target",
    title: "แตะเป้าหมาย",
    instruction: "แตะกล่องเป้าหมายที่ปรากฏบนหน้าจอให้เร็วที่สุด",
    voice: "ทดสอบที่สอง แตะเป้าหมาย โปรดยกมือแตะกล่องสีฟ้าให้เร็วที่สุด",
    metricLabel: "แตะโดน",
    demo: "ตามเป้า",
  },
  {
    key: "openclose",
    title: "กำและแบมือ",
    instruction: "กำมือและแบมือสลับกันให้กว้างและเร็วที่สุด",
    voice: "ทดสอบที่สาม กำและแบมือ โปรดกำมือและแบมือสลับกันให้กว้างและเร็วที่สุด",
    metricLabel: "จำนวนครั้ง",
    demo: "กำมือ แล้วแบมือ",
  },
];

const BRIEF_POINTS = [
  {
    title: "โจทย์จาก PDF",
    text: "ตรวจสอบความคล่องของมือผ่านวิดีโอ เพื่อดูว่าผู้ใช้ถนัดมือข้างไหนจริง ๆ",
  },
  {
    title: "เกณฑ์ทำนาย",
    text: "ใช้ Speed, Accuracy และ Quality of movements เพื่อเปรียบเทียบซ้าย-ขวา",
  },
  {
    title: "เป้าหมายสุขภาพ",
    text: "แยก Natural Dominance ออกจาก Learned Non-Use และเชื่อมกลับสู่ ADL Integration",
  },
];

const initialTestUi = {
  testIndex: 0,
  hand: "right",
  metricLabel: "Metric",
  metricValue: 0,
  timer: "8.0s",
  progress: 0,
  status: "พร้อมเริ่ม",
  countdown: null,
  demo: null,
  target: null,
  targetHit: false,
  showTarget: false,
  switchTitle: "",
  switchText: "",
};

const initialSetupHold = {
  holding: false,
  remaining: AUTO_START_HOLD_MS / 1000,
  progress: 0,
};

function makeResults() {
  return {
    left: { tapping: null, target: null, openclose: null },
    right: { tapping: null, target: null, openclose: null },
  };
}

function App() {
  const [view, setView] = useState("workspace");
  const [modelStatus, setModelStatus] = useState({
    ready: false,
    progress: 8,
    label: "กำลังเตรียม AI vision model",
    error: "",
  });
  const [hands, setHands] = useState({ left: false, right: false });
  const [cameraError, setCameraError] = useState("");
  const [session, setSession] = useState({
    participant: "HM-001",
    assessor: "",
    dominantHand: "unknown",
  });
  const [testUi, setTestUi] = useState(initialTestUi);
  const [setupHold, setSetupHold] = useState(initialSetupHold);
  const [scores, setScores] = useState(null);
  const [rawResults, setRawResults] = useState(makeResults());

  const viewRef = useRef(view);
  const sourceVideoRef = useRef(null);
  const setupVideoRef = useRef(null);
  const testVideoRef = useRef(null);
  const setupCanvasRef = useRef(null);
  const testCanvasRef = useRef(null);
  const landmarkerRef = useRef(null);
  const streamRef = useRef(null);
  const animationFrameRef = useRef(null);
  const lastDetectionTimeRef = useRef(0);
  const lastHandsRef = useRef({ left: false, right: false });
  const metricValueRef = useRef(0);
  const testRunningRef = useRef(false);
  const testStartRef = useRef(0);
  const currentTestRef = useRef(0);
  const currentHandRef = useRef("right");
  const rawResultsRef = useRef(makeResults());
  const tapStateRef = useRef(null);
  const targetStateRef = useRef(null);
  const openCloseStateRef = useRef(null);
  const isAssessmentRunningRef = useRef(false);
  const setupHoldStartRef = useRef(0);
  const autoStartQueuedRef = useRef(false);
  const lastSetupHoldUiRef = useRef(initialSetupHold);

  const modelReady = modelStatus.ready && !modelStatus.error;
  const bothHandsReady = hands.left && hands.right;

  useEffect(() => {
    viewRef.current = view;
  }, [view]);

  useEffect(() => {
    let cancelled = false;

    async function loadModel() {
      try {
        setModelStatus({
          ready: false,
          progress: 18,
          label: "กำลังโหลด MediaPipe runtime",
          error: "",
        });
        const vision = await FilesetResolver.forVisionTasks(WASM_URL);

        setModelStatus({
          ready: false,
          progress: 52,
          label: "กำลังโหลด Hand Landmarker",
          error: "",
        });

        let handLandmarker;
        try {
          handLandmarker = await createLandmarker(vision, "GPU");
        } catch {
          handLandmarker = await createLandmarker(vision, "CPU");
        }

        if (cancelled) {
          handLandmarker.close?.();
          return;
        }

        landmarkerRef.current = handLandmarker;
        setModelStatus({
          ready: true,
          progress: 100,
          label: "AI model พร้อมใช้งาน",
          error: "",
        });
      } catch (error) {
        setModelStatus({
          ready: false,
          progress: 0,
          label: "โหลดโมเดลไม่สำเร็จ",
          error: error?.message || "ไม่สามารถโหลด AI model ได้",
        });
      }
    }

    loadModel();

    return () => {
      cancelled = true;
      stopCamera();
      landmarkerRef.current?.close?.();
    };
  }, []);

  function showView(nextView) {
    viewRef.current = nextView;
    setView(nextView);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function updateSession(field, value) {
    setSession((prev) => ({ ...prev, [field]: value }));
  }

  async function createLandmarker(vision, delegate) {
    return HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: MODEL_URL,
        delegate,
      },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  }

  async function startCamera() {
    if (!modelReady) return;

    setCameraError("");
    resetSetupAutoStart();
    showView("camera");

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;

      const videos = [sourceVideoRef.current, setupVideoRef.current, testVideoRef.current].filter(Boolean);
      videos.forEach((video) => {
        video.srcObject = stream;
        video.muted = true;
      });

      await Promise.all(videos.map((video) => waitForVideo(video)));
      await Promise.all(videos.map((video) => video.play().catch(() => null)));
      sizeCanvases();
      startDetectionLoop();
    } catch (error) {
      setCameraError(error?.message || "ไม่สามารถเปิดกล้องได้");
    }
  }

  function waitForVideo(video) {
    if (!video) return Promise.resolve();
    if (video.readyState >= 2 && video.videoWidth > 0) return Promise.resolve();

    return new Promise((resolve) => {
      video.onloadedmetadata = () => resolve();
    });
  }

  function sizeCanvases() {
    const source = sourceVideoRef.current;
    if (!source?.videoWidth) return;

    [setupCanvasRef.current, testCanvasRef.current].filter(Boolean).forEach((canvas) => {
      canvas.width = source.videoWidth;
      canvas.height = source.videoHeight;
    });
  }

  function startDetectionLoop() {
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
    }

    const loop = () => {
      animationFrameRef.current = requestAnimationFrame(loop);

      const source = sourceVideoRef.current;
      const landmarker = landmarkerRef.current;
      if (!source?.videoWidth || source.readyState < 2 || !landmarker) return;

      const now = performance.now();
      if (now - lastDetectionTimeRef.current < 33) return;
      lastDetectionTimeRef.current = now;

      let detection = null;
      try {
        detection = landmarker.detectForVideo(source, now);
      } catch {
        return;
      }

      drawDetection(detection);

      if (testRunningRef.current) {
        updateTimer(now);
        processTestFrame(detection, now);
      }
    };

    loop();
  }

  function drawDetection(detection) {
    clearCanvas(setupCanvasRef.current);
    clearCanvas(testCanvasRef.current);

    if (!detection?.landmarks?.length) {
      updateDetectedHands({ left: false, right: false });
      if (viewRef.current === "camera") resetSetupAutoStart();
      return;
    }

    if (viewRef.current === "camera") {
      const leftLandmarks = getLandmarksForHand(detection, "left");
      const rightLandmarks = getLandmarksForHand(detection, "right");
      const nextHands = { left: Boolean(leftLandmarks), right: Boolean(rightLandmarks) };
      updateDetectedHands(nextHands);
      updateSetupAutoStart(nextHands.left && nextHands.right, performance.now());
      if (leftLandmarks) drawHandLandmarks(leftLandmarks, setupCanvasRef.current, "left");
      if (rightLandmarks) drawHandLandmarks(rightLandmarks, setupCanvasRef.current, "right");
      return;
    }

    if (viewRef.current === "test") {
      detection.landmarks.forEach((landmarks, index) => {
        const label = detection.handedness?.[index]?.[0]?.categoryName?.toLowerCase() || "hand";
        drawHandLandmarks(landmarks, testCanvasRef.current, label);
      });
    }
  }

  function clearCanvas(canvas) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function drawHandLandmarks(landmarks, canvas, handLabel) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const stroke = handLabel === "left" ? "rgba(14, 165, 233, 0.92)" : "rgba(16, 185, 129, 0.92)";

    ctx.strokeStyle = stroke;
    ctx.lineWidth = 4;
    HAND_CONNECTIONS.forEach(([a, b]) => {
      ctx.beginPath();
      ctx.moveTo(landmarks[a].x * w, landmarks[a].y * h);
      ctx.lineTo(landmarks[b].x * w, landmarks[b].y * h);
      ctx.stroke();
    });

    ctx.fillStyle = stroke;
    landmarks.forEach((landmark) => {
      ctx.beginPath();
      ctx.arc(landmark.x * w, landmark.y * h, 5, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  function updateDetectedHands(nextHands) {
    const last = lastHandsRef.current;
    if (last.left === nextHands.left && last.right === nextHands.right) return;
    lastHandsRef.current = nextHands;
    setHands(nextHands);
  }

  function updateSetupAutoStart(isReady, now) {
    if (viewRef.current !== "camera") return;

    if (!isReady || isAssessmentRunningRef.current || autoStartQueuedRef.current) {
      if (!autoStartQueuedRef.current) resetSetupAutoStart();
      return;
    }

    if (!setupHoldStartRef.current) {
      setupHoldStartRef.current = now;
      speak("พบมือทั้งสองข้างแล้ว ยกค้างไว้เพื่อเริ่มอัตโนมัติ");
    }

    const elapsed = now - setupHoldStartRef.current;
    const remaining = Math.max(0, (AUTO_START_HOLD_MS - elapsed) / 1000);
    const progress = clamp((elapsed / AUTO_START_HOLD_MS) * 100, 0, 100);
    setSetupHoldThrottled({ holding: true, remaining, progress });

    if (elapsed >= AUTO_START_HOLD_MS) {
      autoStartQueuedRef.current = true;
      setSetupHoldThrottled({ holding: true, remaining: 0, progress: 100 }, true);
      runAllTests();
    }
  }

  function resetSetupAutoStart() {
    setupHoldStartRef.current = 0;
    if (!isAssessmentRunningRef.current) autoStartQueuedRef.current = false;
    setSetupHoldThrottled(initialSetupHold);
  }

  function setSetupHoldThrottled(nextSetupHold, force = false) {
    const last = lastSetupHoldUiRef.current;
    const next = {
      holding: nextSetupHold.holding,
      remaining: Number(nextSetupHold.remaining.toFixed(1)),
      progress: nextSetupHold.progress,
    };

    if (
      !force &&
      last.holding === next.holding &&
      Math.abs(last.remaining - next.remaining) < 0.1 &&
      Math.abs(last.progress - next.progress) < 3
    ) {
      return;
    }

    lastSetupHoldUiRef.current = next;
    setSetupHold(next);
  }

  function getLandmarksForHand(detection, desiredHand) {
    if (!detection?.landmarks?.length) return null;

    const detectedHands = detection.landmarks.map((landmarks, index) => {
      const mpLabel = detection.handedness?.[index]?.[0]?.categoryName;
      const mpHand = mpLabel ? mpLabel.toLowerCase() : null;
      const wrist = landmarks[0];
      return {
        landmarks,
        mpHand,
        x: wrist.x,
        scale: getHandScale(landmarks),
      };
    });

    detectedHands.sort((a, b) => b.scale - a.scale);
    const userHands = detectedHands.slice(0, 2);

    if (userHands.length === 2) {
      const sortedByX = [...userHands].sort((a, b) => a.x - b.x);
      const rightHand = sortedByX[0];
      const leftHand = sortedByX[1];
      return desiredHand === "right" ? rightHand.landmarks : leftHand.landmarks;
    }

    if (userHands.length === 1) {
      const hand = userHands[0];
      let classifiedAs = null;

      if (hand.x < 0.42) classifiedAs = "right";
      if (hand.x > 0.58) classifiedAs = "left";
      if (!classifiedAs) {
        classifiedAs = testRunningRef.current ? currentHandRef.current : hand.mpHand || "right";
      }

      return classifiedAs === desiredHand ? hand.landmarks : null;
    }

    return null;
  }

  function getHandScale(landmarks) {
    if (!landmarks || landmarks.length < 10) return 0.1;
    const wrist = landmarks[0];
    const middleKnuckle = landmarks[9];
    return Math.hypot(wrist.x - middleKnuckle.x, wrist.y - middleKnuckle.y) || 0.1;
  }

  function processTestFrame(detection, now) {
    const landmarks = getLandmarksForHand(detection, currentHandRef.current);
    if (!landmarks) return;

    if (currentTestRef.current === 0) processFingerTapping(landmarks, now);
    if (currentTestRef.current === 1) processTargetTouch(landmarks, now);
    if (currentTestRef.current === 2) processOpenClose(landmarks);
  }

  function processFingerTapping(landmarks, now) {
    const state = tapStateRef.current;
    if (!state) return;

    const handScale = getHandScale(landmarks);
    const thumb = landmarks[4];
    const index = landmarks[8];
    const relDist = Math.hypot(thumb.x - index.x, thumb.y - index.y) / handScale;

    if (relDist > state.currentMaxAmp) state.currentMaxAmp = relDist;

    if (state.lastState === "open" && relDist < 0.35) {
      state.lastState = "closed";
      if (state.currentMaxAmp > 0) state.amplitudes.push(state.currentMaxAmp);
    } else if (state.lastState === "closed" && relDist > 0.55) {
      state.lastState = "open";
      state.tapCount += 1;
      state.currentMaxAmp = relDist;

      if (state.lastTapTime !== null) {
        state.intervals.push(now - state.lastTapTime);
      }
      state.lastTapTime = now;
    }

    updateMetric(state.tapCount);
  }

  function processTargetTouch(landmarks, now) {
    const state = targetStateRef.current;
    if (!state || state.hitCooldown) return;

    const index = landmarks[8];
    const dx = index.x - state.targetPos.x;
    const dy = index.y - state.targetPos.y;

    if (Math.abs(dx) < 0.15 && Math.abs(dy) < 0.15) {
      state.hitCount += 1;
      state.errors.push(Math.hypot(dx, dy));
      state.reactionTimes.push(now - state.targetShownAt);
      state.hitCooldown = true;
      updateMetric(state.hitCount);
      setTestUi((prev) => ({ ...prev, targetHit: true }));
      window.setTimeout(() => {
        if (targetStateRef.current) targetStateRef.current.hitCooldown = false;
        setTestUi((prev) => ({ ...prev, targetHit: false }));
      }, 180);
      placeNewTarget();
    }
  }

  function processOpenClose(landmarks) {
    const state = openCloseStateRef.current;
    if (!state) return;

    const handScale = getHandScale(landmarks);
    const wrist = landmarks[0];
    const tips = [landmarks[8], landmarks[12], landmarks[16], landmarks[20]];
    const avgDist =
      tips.reduce((sum, tip) => sum + Math.hypot(tip.x - wrist.x, tip.y - wrist.y), 0) / tips.length;
    const relAvgDist = avgDist / handScale;

    if (state.lastState === "open" && relAvgDist < 1.3) {
      state.lastState = "closed";
    } else if (state.lastState === "closed" && relAvgDist > 1.7) {
      state.lastState = "open";
      state.cycleCount += 1;
      state.amplitudes.push(relAvgDist);
    }

    updateMetric(state.cycleCount);
  }

  function updateMetric(nextValue) {
    if (metricValueRef.current === nextValue) return;
    metricValueRef.current = nextValue;
    setTestUi((prev) => ({ ...prev, metricValue: nextValue }));
  }

  function updateTimer(now) {
    const elapsed = now - testStartRef.current;
    const remaining = Math.max(0, (TEST_DURATION_MS - elapsed) / 1000);
    setTestUi((prev) => ({ ...prev, timer: `${remaining.toFixed(1)}s` }));
  }

  function initTapState() {
    tapStateRef.current = {
      tapCount: 0,
      lastState: "open",
      intervals: [],
      lastTapTime: null,
      amplitudes: [],
      currentMaxAmp: 0,
    };
  }

  function initTargetState() {
    targetStateRef.current = {
      hitCount: 0,
      errors: [],
      reactionTimes: [],
      targetPos: { x: 0.5, y: 0.5 },
      targetShownAt: performance.now(),
      hitCooldown: false,
    };
    placeNewTarget();
  }

  function placeNewTarget() {
    const state = targetStateRef.current;
    if (!state) return;

    let nextRegion = TARGET_REGIONS[Math.floor(Math.random() * TARGET_REGIONS.length)];
    let guard = 0;
    while (
      guard < 10 &&
      state.targetPos.x === nextRegion.x &&
      state.targetPos.y === nextRegion.y
    ) {
      nextRegion = TARGET_REGIONS[Math.floor(Math.random() * TARGET_REGIONS.length)];
      guard += 1;
    }

    state.targetPos = nextRegion;
    state.targetShownAt = performance.now();
    setTestUi((prev) => ({ ...prev, target: nextRegion }));
  }

  function initOpenCloseState() {
    openCloseStateRef.current = {
      cycleCount: 0,
      lastState: "open",
      amplitudes: [],
    };
  }

  function extractTappingResults() {
    const state = tapStateRef.current;
    if (!state) return defaultTappingResults();

    const tapFrequency = state.tapCount / (TEST_DURATION_MS / 1000);
    const avgAmplitude = average(state.amplitudes);
    let amplitudeDecremental = 0;

    if (state.amplitudes.length >= 4) {
      const half = Math.floor(state.amplitudes.length / 2);
      const firstHalf = average(state.amplitudes.slice(0, half));
      const secondHalf = average(state.amplitudes.slice(half));
      amplitudeDecremental = Math.max(0, firstHalf - secondHalf);
    }

    const tapConsistency = consistencyFromIntervals(state.intervals);
    return {
      tapFrequency,
      avgAmplitude,
      tapConsistency,
      tapCount: state.tapCount,
      amplitudeDecremental,
    };
  }

  function extractTargetResults() {
    const state = targetStateRef.current;
    if (!state) return defaultTargetResults();

    const avgError = average(state.errors);
    const avgReactionTime = average(state.reactionTimes);
    const errorConsistency = coefficientOfVariation(state.errors, avgError);
    const consistency = consistencyFromIntervals(state.reactionTimes);

    return {
      hitCount: state.hitCount,
      avgError,
      avgReactionTime,
      consistency,
      errorConsistency,
    };
  }

  function extractOpenCloseResults() {
    const state = openCloseStateRef.current;
    if (!state) return defaultOpenCloseResults();

    const avgOpenAmp = average(state.amplitudes);
    return {
      cycleCount: state.cycleCount,
      motionQuality: Math.min(1, avgOpenAmp / 1.9),
    };
  }

  async function runAllTests() {
    if (isAssessmentRunningRef.current) return;
    isAssessmentRunningRef.current = true;

    rawResultsRef.current = makeResults();
    setRawResults(makeResults());
    setScores(null);
    setTestUi(initialTestUi);
    showView("test");

    try {
      speak("กำลังเริ่มการทดสอบ กรุณาเริ่มจากมือขวา");

      for (let testIndex = 0; testIndex < TESTS.length; testIndex += 1) {
        await runTest(testIndex, "right");
        await showSwitchPrompt(
          "สลับเป็นมือซ้าย",
          `ทำแบบทดสอบ ${testIndex + 1} อีกครั้งด้วยมือซ้าย`,
          "โปรดสลับเป็นมือซ้าย",
        );
        await runTest(testIndex, "left");

        if (testIndex < TESTS.length - 1) {
          await showSwitchPrompt(
            "เตรียมแบบทดสอบถัดไป",
            `ต่อไปคือ ${TESTS[testIndex + 1].title}`,
            "เตรียมแบบทดสอบถัดไป",
          );
        }
      }

      const nextScores = computeScores(rawResultsRef.current);
      setScores(nextScores);
      speak("การประเมินเสร็จสมบูรณ์ ระบบแสดงผลแล้ว");
      showView("results");
      stopCamera();
    } finally {
      isAssessmentRunningRef.current = false;
      testRunningRef.current = false;
    }
  }

  async function runTest(testIndex, hand) {
    const test = TESTS[testIndex];
    currentTestRef.current = testIndex;
    currentHandRef.current = hand;
    metricValueRef.current = 0;

    setTestUi((prev) => ({
      ...prev,
      testIndex,
      hand,
      metricLabel: test.metricLabel,
      metricValue: 0,
      timer: "8.0s",
      status: "ฟังคำสั่งและเตรียมมือ",
      countdown: null,
      demo: test.demo,
      showTarget: false,
      target: null,
      targetHit: false,
    }));

    speak(`${test.voice} สาม สอง หนึ่ง เริ่ม`);
    await showCountdown();

    if (test.key === "tapping") initTapState();
    if (test.key === "target") initTargetState();
    if (test.key === "openclose") initOpenCloseState();

    setTestUi((prev) => ({
      ...prev,
      demo: null,
      status: "กำลังทดสอบ",
      showTarget: test.key === "target",
    }));

    testStartRef.current = performance.now();
    testRunningRef.current = true;
    await sleep(TEST_DURATION_MS);
    testRunningRef.current = false;

    const result =
      test.key === "tapping"
        ? extractTappingResults()
        : test.key === "target"
          ? extractTargetResults()
          : extractOpenCloseResults();

    rawResultsRef.current = {
      ...rawResultsRef.current,
      [hand]: {
        ...rawResultsRef.current[hand],
        [test.key]: result,
      },
    };
    setRawResults(rawResultsRef.current);

    const completed = testIndex * 2 + (hand === "left" ? 2 : 1);
    setTestUi((prev) => ({
      ...prev,
      timer: "0.0s",
      status: "เสร็จสิ้น",
      showTarget: false,
      target: null,
      progress: (completed / TOTAL_SUB_TESTS) * 100,
    }));
    await sleep(650);
  }

  async function showCountdown() {
    for (let count = COUNTDOWN_SECONDS; count > 0; count -= 1) {
      setTestUi((prev) => ({ ...prev, countdown: count }));
      await sleep(1000);
    }
    setTestUi((prev) => ({ ...prev, countdown: null }));
  }

  async function showSwitchPrompt(title, text, voiceText) {
    setTestUi((prev) => ({ ...prev, switchTitle: title, switchText: text }));
    showView("switch");
    speak(voiceText);
    await sleep(2800);
    showView("test");
  }

  function resetProduct() {
    stopCamera();
    resetSetupAutoStart();
    rawResultsRef.current = makeResults();
    setRawResults(makeResults());
    setScores(null);
    setHands({ left: false, right: false });
    lastHandsRef.current = { left: false, right: false };
    setCameraError("");
    setTestUi(initialTestUi);
    showView("workspace");
  }

  function stopCamera() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    [sourceVideoRef.current, setupVideoRef.current, testVideoRef.current].filter(Boolean).forEach((video) => {
      video.pause?.();
      video.srcObject = null;
    });

    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = null;
    }

    clearCanvas(setupCanvasRef.current);
    clearCanvas(testCanvasRef.current);
  }

  function exportReport() {
    if (!scores) return;

    const ai = computeAsymmetry(scores);
    const classification = classifyAsymmetry(ai);
    const report = buildReport({
      session,
      scores,
      rawResults,
      ai,
      classification,
    });

    navigator.clipboard?.writeText(report).catch(() => null);

    const blob = new Blob([report], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `handmirror-report-${session.participant || "session"}.txt`;
    anchor.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="product-shell">
      <video ref={sourceVideoRef} className="source-video" playsInline muted />
      <Topbar modelStatus={modelStatus} onReset={resetProduct} />

      <main className="app-main">
        <StepProgress view={view} />

        <WorkspaceView
          active={view === "workspace"}
          session={session}
          modelReady={modelReady}
          modelStatus={modelStatus}
          onSessionChange={updateSession}
          onStartCamera={startCamera}
        />

        <CameraView
          active={view === "camera"}
          setupVideoRef={setupVideoRef}
          setupCanvasRef={setupCanvasRef}
          hands={hands}
          setupHold={setupHold}
          modelReady={modelReady}
          cameraError={cameraError}
          onBack={resetProduct}
          bothHandsReady={bothHandsReady}
          running={isAssessmentRunningRef.current}
        />

        <TestView
          active={view === "test"}
          testVideoRef={testVideoRef}
          testCanvasRef={testCanvasRef}
          testUi={testUi}
        />

        <SwitchView active={view === "switch"} testUi={testUi} />

        <ResultsView
          active={view === "results"}
          session={session}
          scores={scores}
          rawResults={rawResults}
          onRestart={resetProduct}
          onExport={exportReport}
        />
      </main>
    </div>
  );
}

function Topbar({ modelStatus, onReset }) {
  return (
    <header className="topbar">
      <div className="brand-lockup">
        <div className="brand-mark">
          <Hand size={24} strokeWidth={2.4} />
        </div>
        <div>
          <strong>ระบบประเมินความคล่องมือ</strong>
          <span>HandMirror AI</span>
        </div>
      </div>

      <div className="topbar-actions">
        <div className={`system-pill ${modelStatus.ready ? "ready" : modelStatus.error ? "error" : ""}`}>
          {modelStatus.ready ? <CheckCircle2 size={18} /> : <BrainCircuit size={18} />}
          <span>{modelStatus.ready ? "ระบบพร้อมใช้งาน" : modelStatus.error ? "เกิดข้อผิดพลาด" : "กำลังเตรียมระบบ..."}</span>
        </div>
        <button className="icon-button" type="button" onClick={onReset} aria-label="เริ่มต้นใหม่">
          <RotateCcw size={20} />
        </button>
      </div>
    </header>
  );
}

function StepProgress({ view }) {
  const steps = [
    { label: "กรอกข้อมูล", emoji: "📋" },
    { label: "เปิดกล้อง", emoji: "📷" },
    { label: "ทดสอบมือ", emoji: "✋" },
    { label: "ดูผลประเมิน", emoji: "📊" },
  ];

  let activeIndex = 0;
  if (view === "camera") activeIndex = 1;
  else if (view === "test" || view === "switch") activeIndex = 2;
  else if (view === "results") activeIndex = 3;

  return (
    <div className="stepper-wrapper">
      {steps.map((step, idx) => {
        const isCompleted = idx < activeIndex;
        const isActive = idx === activeIndex;
        return (
          <div
            key={idx}
            className={`stepper-item ${isActive ? "active" : ""} ${isCompleted ? "completed" : ""}`}
          >
            <div className="stepper-circle">
              {isCompleted ? "✓" : step.emoji}
            </div>
            <div className="stepper-content">
              <span className="stepper-title">{step.label}</span>
              <span className="stepper-subtitle">ขั้นตอนที่ {idx + 1}</span>
            </div>
            {idx < steps.length - 1 && <div className="stepper-line" />}
          </div>
        );
      })}
    </div>
  );
}

function WorkspaceView({ active, session, modelReady, modelStatus, onSessionChange, onStartCamera }) {
  return (
    <section className={`screen workspace-screen ${active ? "active" : ""}`}>
      <div className="workspace-grid">
        <div className="product-panel intake-panel">
          <div className="panel-kicker">
            <ClipboardCheck size={20} />
            ขั้นตอนที่ 1
          </div>
          <h1>ตรวจสอบความคล่องของมือ</h1>
          <p className="lead">
            ระบบจะช่วยดูว่าคุณใช้มือซ้ายและมือขวาได้คล่องแค่ไหน
            โดยการทำท่าทางง่าย ๆ หน้ากล้อง ใช้เวลาประมาณ 2 นาที
          </p>

          <div className="brief-list">
            <div className="brief-item">
              <strong>📷 ใช้กล้องถ่ายวิดีโอ</strong>
              <span>ระบบจะมองมือของคุณผ่านกล้อง ไม่ต้องสัมผัสจอ</span>
            </div>
            <div className="brief-item">
              <strong>✋ ทำท่าทาง 3 อย่าง</strong>
              <span>แตะนิ้ว, แตะเป้าหมาย, กำ-แบมือ ทั้งมือซ้ายและมือขวา</span>
            </div>
            <div className="brief-item">
              <strong>📊 ดูผลทันที</strong>
              <span>ระบบจะบอกว่ามือข้างไหนทำได้ดีกว่า พร้อมคำแนะนำ</span>
            </div>
          </div>

          <div className="session-form">
            <label>
              <span>รหัสผู้เข้าประเมิน</span>
              <input
                value={session.participant}
                onChange={(event) => onSessionChange("participant", event.target.value)}
                placeholder="เช่น HM-001"
              />
            </label>
            <label>
              <span>ชื่อผู้ดูแล / ผู้ประเมิน</span>
              <input
                value={session.assessor}
                onChange={(event) => onSessionChange("assessor", event.target.value)}
                placeholder="กรอกชื่อ-นามสกุล"
              />
            </label>
            <label>
              <span>ปกติถนัดมือข้างไหน?</span>
              <select
                value={session.dominantHand}
                onChange={(event) => onSessionChange("dominantHand", event.target.value)}
              >
                <option value="unknown">ไม่ทราบ / ไม่แน่ใจ</option>
                <option value="right">ถนัดขวา</option>
                <option value="left">ถนัดซ้าย</option>
              </select>
            </label>
          </div>

          <div className="status-block">
            <div className="status-row">
              <span>{modelReady ? "✅ ระบบพร้อมแล้ว" : modelStatus.error ? "❌ เกิดข้อผิดพลาด" : "⏳ กำลังเตรียมระบบ..."}</span>
              <strong>{modelStatus.error ? "ผิดพลาด" : `${modelStatus.progress}%`}</strong>
            </div>
            <div className="model-progress">
              <span style={{ width: `${modelStatus.progress}%` }} />
            </div>
            {modelStatus.error ? <p className="inline-error">{modelStatus.error}</p> : null}
          </div>

          <button className="primary-button full-width" type="button" onClick={onStartCamera} disabled={!modelReady}>
            <Camera size={24} />
            เปิดกล้องเพื่อเริ่มประเมิน
            <ArrowRight size={24} />
          </button>
        </div>

        <div className="product-panel protocol-panel">
          <div className="panel-kicker">
            <Activity size={20} />
            ขั้นตอนการทดสอบ
          </div>
          <h2>ระบบจะทดสอบอะไรบ้าง?</h2>

          <div className="protocol-steps">
            <ProtocolStep
              index="1"
              title="แตะนิ้วโป้งกับนิ้วชี้"
              text="แตะนิ้วซ้ำ ๆ ให้เร็วที่สุด ทำทั้งมือซ้ายและมือขวา"
            />
            <ProtocolStep
              index="2"
              title="แตะเป้าหมายบนจอ"
              text="ยกมือไปแตะกล่องสีฟ้าที่ปรากฏบนจอให้ตรง"
            />
            <ProtocolStep
              index="3"
              title="กำมือ-แบมือ"
              text="กำมือแน่น ๆ แล้วแบออก ทำสลับกันให้เร็วที่สุด"
            />
          </div>

          <div className="protocol-note">
            ⏱ ใช้เวลาประมาณ 2 นาที · ผลนี้เป็นการคัดกรอง ไม่ใช่การวินิจฉัยโรค
          </div>
        </div>
      </div>
    </section>
  );
}

function MetricTile({ icon, label, value }) {
  return (
    <div className="metric-tile">
      {icon}
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ProtocolStep({ index, title, text }) {
  return (
    <div className="protocol-step">
      <strong>{index}</strong>
      <div>
        <span>{title}</span>
        <p>{text}</p>
      </div>
    </div>
  );
}

function WorkflowStep({ icon, title, text }) {
  return (
    <div className="workflow-step">
      <div className="step-icon">{icon}</div>
      <div>
        <strong>{title}</strong>
        <span>{text}</span>
      </div>
    </div>
  );
}

function CameraView({
  active,
  setupVideoRef,
  setupCanvasRef,
  hands,
  setupHold,
  cameraError,
  onBack,
  bothHandsReady,
  running,
}) {
  const autoStartText = running
    ? "กำลังเริ่มการประเมิน"
    : bothHandsReady
      ? `เริ่มอัตโนมัติใน ${setupHold.remaining.toFixed(1)} วินาที`
      : "ยกมือทั้งสองข้างค้างไว้ในกรอบ";

  return (
    <section className={`screen camera-screen ${active ? "active" : ""}`}>
      <div className="camera-layout">
        <div className="camera-stage">
          <video ref={setupVideoRef} autoPlay playsInline muted />
          <canvas ref={setupCanvasRef} />
          <div className="camera-overlay-label">Live hand tracking</div>
        </div>

        <aside className="product-panel camera-panel">
          <div className="panel-kicker">
            <Camera size={20} />
            ขั้นตอนที่ 2
          </div>
          <h2>วางมือให้ตรงกรอบ</h2>
          <p className="lead">
            ขยับมือทั้งสองข้างเข้ามาในกรอบกล้องจนขึ้นว่า "พบแล้ว"
            กรุณาทำในที่ที่แสงสว่างเพียงพอ
          </p>

          <div className="hand-readiness">
            <HandReady label="มือซ้าย" ready={hands.left} />
            <HandReady label="มือขวา" ready={hands.right} />
          </div>

          <div className={`auto-start-card ${bothHandsReady ? "ready" : ""}`}>
            <Timer size={24} />
            <div>
              <strong>{autoStartText}</strong>
              <span>(ไม่ต้องกดปุ่ม แค่ถือมือค้างไว้ ระบบจะเริ่มเอง)</span>
              <div className="auto-start-progress">
                <span style={{ width: `${setupHold.progress}%` }} />
              </div>
            </div>
          </div>

          {cameraError ? (
            <div className="error-callout">
              <AlertTriangle size={24} />
              <span>{cameraError}</span>
            </div>
          ) : null}

          <button className="secondary-button full-width" type="button" onClick={onBack}>
            ย้อนกลับไปแก้ไขข้อมูล
          </button>
        </aside>
      </div>
    </section>
  );
}

function HandReady({ label, ready }) {
  return (
    <div className={`hand-ready ${ready ? "ready" : ""}`}>
      {ready ? <CheckCircle2 size={18} /> : <Hand size={18} />}
      <span>{label}</span>
      <strong>{ready ? "พบแล้ว" : "รอจับภาพ"}</strong>
    </div>
  );
}

function TestView({ active, testVideoRef, testCanvasRef, testUi }) {
  const test = TESTS[testUi.testIndex] || TESTS[0];
  const handLabel = testUi.hand === "right" ? "มือขวา" : "มือซ้าย";

  return (
    <section className={`screen test-screen ${active ? "active" : ""}`}>
      <div className="test-layout">
        <div className="test-toolbar">
          <div>
            <span className="test-step">แบบทดสอบที่ {testUi.testIndex + 1} / 3</span>
            <h2>{test.title}</h2>
            <p className="lead">{test.instruction}</p>
          </div>
          <div className="hand-chip">
            <Hand size={24} />
            กำลังทดสอบ: {handLabel}
          </div>
        </div>

        <div className="test-stage">
          <video ref={testVideoRef} autoPlay playsInline muted />
          <canvas ref={testCanvasRef} />

          {testUi.showTarget && testUi.target ? (
            <div
              className={`target-box ${testUi.targetHit ? "hit" : ""}`}
              style={{
                left: `${(1 - testUi.target.x) * 100}%`,
                top: `${testUi.target.y * 100}%`,
              }}
            />
          ) : null}

          {testUi.demo ? (
            <div className="demo-chip">
              <Sparkles size={24} />
              <span>{testUi.demo}</span>
            </div>
          ) : null}

          {testUi.countdown ? (
            <div className="countdown-layer">
              <span>{testUi.countdown}</span>
            </div>
          ) : null}

          <div className="live-metric">
            <span>{testUi.metricLabel}</span>
            <strong>{testUi.metricValue}</strong>
          </div>
        </div>

        <div className="test-footer">
          <div className="test-progress">
            <span style={{ width: `${testUi.progress}%` }} />
          </div>
          <div className="timer-pill">
            <Timer size={20} />
            {testUi.timer}
          </div>
          <span className="test-status">{testUi.status}</span>
        </div>
      </div>
    </section>
  );
}

function SwitchView({ active, testUi }) {
  return (
    <section className={`screen switch-screen ${active ? "active" : ""}`}>
      <div className="product-panel switch-panel">
        <div className="switch-icon">
          <RotateCcw size={64} />
        </div>
        <h2>{testUi.switchTitle || "พักสักครู่..."}</h2>
        <p className="lead">{testUi.switchText || "ระบบกำลังเปลี่ยนไปยังขั้นตอนถัดไป"}</p>
        <div className="model-progress">
          <span style={{ width: `${testUi.progress}%` }} />
        </div>
      </div>
    </section>
  );
}

function ResultsView({ active, session, scores, rawResults, onRestart, onExport }) {
  const radarRef = useRef(null);
  const barRef = useRef(null);

  const analysis = useMemo(() => {
    if (!scores) return null;
    const ai = computeAsymmetry(scores);
    const classification = classifyAsymmetry(ai);
    const dominance = interpretDominance(scores, session.dominantHand, ai);
    const recommendations = buildRecommendations(scores, ai);
    return { ai, classification, dominance, recommendations };
  }, [scores, session.dominantHand]);

  useEffect(() => {
    if (!active || !scores || !radarRef.current || !barRef.current) return undefined;

    const radarChart = new Chart(radarRef.current, {
      type: "radar",
      data: {
        labels: ["ความเร็ว", "ความแม่นยำ", "คุณภาพ"],
        datasets: [
          {
            label: "มือซ้าย",
            data: [scores.left.speed, scores.left.accuracy, scores.left.quality],
            backgroundColor: "rgba(14, 165, 233, 0.16)",
            borderColor: "#0ea5e9",
            pointBackgroundColor: "#0ea5e9",
            borderWidth: 2,
          },
          {
            label: "มือขวา",
            data: [scores.right.speed, scores.right.accuracy, scores.right.quality],
            backgroundColor: "rgba(16, 185, 129, 0.16)",
            borderColor: "#10b981",
            pointBackgroundColor: "#10b981",
            borderWidth: 2,
          },
        ],
      },
        options: {
          maintainAspectRatio: false,
          scales: {
            r: {
              beginAtZero: true,
              max: 100,
            ticks: { color: "#475569", backdropColor: "transparent", stepSize: 20 },
            grid: { color: "rgba(71, 85, 105, 0.2)" },
            angleLines: { color: "rgba(71, 85, 105, 0.2)" },
            pointLabels: { color: "#1e293b", font: { size: 14, weight: 600 } },
            },
          },
          plugins: {
          legend: { labels: { color: "#1e293b", font: { size: 14, weight: 500 }, boxWidth: 12 } },
          },
        },
      });

    const barChart = new Chart(barRef.current, {
      type: "bar",
      data: {
        labels: ["ความเร็ว", "ความแม่นยำ", "คุณภาพ", "รวม"],
        datasets: [
          {
            label: "มือซ้าย",
            data: [scores.left.speed, scores.left.accuracy, scores.left.quality, scores.left.overall],
            backgroundColor: "#0ea5e9",
            borderRadius: 6,
          },
          {
            label: "มือขวา",
            data: [scores.right.speed, scores.right.accuracy, scores.right.quality, scores.right.overall],
            backgroundColor: "#10b981",
            borderRadius: 6,
          },
        ],
      },
        options: {
          maintainAspectRatio: false,
          scales: {
            y: {
              beginAtZero: true,
              max: 100,
            ticks: { color: "#475569", font: { size: 14 } },
            grid: { color: "rgba(71, 85, 105, 0.15)" },
            },
          x: {
            ticks: { color: "#1e293b", font: { size: 14, weight: 500 } },
            grid: { display: false },
          },
        },
        plugins: {
          legend: { labels: { color: "#1e293b", font: { size: 14, weight: 500 }, boxWidth: 12 } },
        },
      },
    });

    return () => {
      radarChart.destroy();
      barChart.destroy();
    };
  }, [active, scores]);

  if (!active) return <section className="screen results-screen" />;

  if (!scores || !analysis) {
    return (
      <section className="screen results-screen active">
        <div className="product-panel">
          <h2>ยังไม่มีผลการประเมิน</h2>
          <button className="primary-button" type="button" onClick={onRestart}>
            กลับไปเริ่มใหม่
          </button>
        </div>
      </section>
    );
  }

  const circumference = 326.73;
  const gaugeValue = Math.min(100, Math.max(0, analysis.ai));

  return (
    <section className="screen results-screen active">
      <div className="results-header">
        <div>
          <div className="panel-kicker">
            <Gauge size={20} />
            ขั้นตอนที่ 4
          </div>
          <h1>ผลประเมินของคุณ</h1>
          <p className="lead">
            รหัสผู้รับบริการ: {session.participant || "-"} · แจ้งไว้ว่าถนัดมือ{" "}
            {session.dominantHand === "right" ? "ขวา" : session.dominantHand === "left" ? "ซ้าย" : "ไม่แน่ใจ"}
          </p>
        </div>
        <div className="results-actions">
          <button className="secondary-button" type="button" onClick={onRestart}>
            <RotateCcw size={20} />
            เริ่มทดสอบใหม่
          </button>
          <button className="primary-button" type="button" onClick={onExport}>
            <Download size={20} />
            บันทึกผล
          </button>
        </div>
      </div>

      <div className="results-grid">
        <div className="result-panel gauge-panel">
          <h3>ความแตกต่างระหว่างมือซ้ายและขวา</h3>
          <div className="gauge-wrap">
            <svg viewBox="0 0 120 120" aria-label="ความต่างของมือ">
              <circle className="gauge-track" cx="60" cy="60" r="52" />
              <circle
                className="gauge-arc"
                cx="60"
                cy="60"
                r="52"
                stroke={analysis.classification.color}
                strokeDasharray={`${(gaugeValue / 100) * circumference} ${circumference}`}
              />
            </svg>
            <strong>{Math.round(analysis.ai)}%</strong>
          </div>
          <div className={`classification-badge ${analysis.classification.level}`}>
            {analysis.classification.badge}
          </div>
          <p className="lead" style={{ textAlign: "center" }}>{analysis.classification.text}</p>
          <div className="dominance-callout">
            <strong style={{ fontSize: "22px" }}>{analysis.dominance.title}</strong>
            <span style={{ fontSize: "18px", display: "block", marginTop: "8px" }}>{analysis.dominance.text}</span>
          </div>
        </div>

        <div className="result-panel recommendation-panel">
          <h3>คำแนะนำสำหรับการดูแลตัวเอง</h3>
          <ul>
            {analysis.recommendations.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
          <small>หมายเหตุ: ผลประเมินนี้เป็นเพียงเครื่องมือช่วยคัดกรองเบื้องต้น หากมีข้อสงสัยควรปรึกษาแพทย์</small>
        </div>

        <div className="result-panel scores-panel">
          <h3>ตารางคะแนนความคล่องมือ</h3>
          <table>
            <thead>
              <tr>
                <th>หัวข้อ</th>
                <th>มือซ้าย</th>
                <th>มือขวา</th>
              </tr>
            </thead>
            <tbody>
              <ScoreRow label="ความเร็ว (รวดเร็วทันใจ)" left={scores.left.speed} right={scores.right.speed} />
              <ScoreRow label="ความแม่นยำ (ตรงจุดเป้าหมาย)" left={scores.left.accuracy} right={scores.right.accuracy} />
              <ScoreRow label="คุณภาพ (ลื่นไหล ไม่กระตุก)" left={scores.left.quality} right={scores.right.quality} />
              <ScoreRow label="คะแนนรวม" left={scores.left.overall} right={scores.right.overall} strong />
            </tbody>
          </table>
        </div>

        <div className="result-panel chart-panel">
          <h3>กราฟเปรียบเทียบความคล่องมือ (ซ้าย vs ขวา)</h3>
          <div className="charts-container">
            <div className="chart-box">
              <canvas ref={radarRef} />
            </div>
            <div className="chart-box">
              <canvas ref={barRef} />
            </div>
          </div>
        </div>

        <div className="result-panel raw-panel">
          <h3>ข้อมูลสถิติเบื้องต้น (สำหรับผู้ดูแล)</h3>
          <RawSignalList rawResults={rawResults} />
        </div>
      </div>
    </section>
  );
}

function ScoreRow({ label, left, right, strong = false }) {
  return (
    <tr className={strong ? "strong-row" : ""}>
      <td>{label}</td>
      <td>{formatScore(left)}</td>
      <td>{formatScore(right)}</td>
    </tr>
  );
}

function RawSignalList({ rawResults }) {
  const left = rawResults.left;
  const right = rawResults.right;
  return (
    <dl className="raw-list">
      <div>
        <dt>Finger taps</dt>
        <dd>
          ซ้าย {left.tapping?.tapCount ?? 0} · ขวา {right.tapping?.tapCount ?? 0}
        </dd>
      </div>
      <div>
        <dt>Target hits</dt>
        <dd>
          ซ้าย {left.target?.hitCount ?? 0} · ขวา {right.target?.hitCount ?? 0}
        </dd>
      </div>
      <div>
        <dt>Open-close cycles</dt>
        <dd>
          ซ้าย {left.openclose?.cycleCount ?? 0} · ขวา {right.openclose?.cycleCount ?? 0}
        </dd>
      </div>
    </dl>
  );
}

function speak(text) {
  if (!("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "th-TH";
  utterance.rate = 1;
  window.speechSynthesis.speak(utterance);
}

function sleep(ms) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

function average(values) {
  if (!values.length) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function coefficientOfVariation(values, mean = average(values)) {
  if (values.length <= 1 || mean <= 0) return 0;
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
  return Math.sqrt(variance) / mean;
}

function consistencyFromIntervals(intervals) {
  if (intervals.length === 1) return 1;
  if (intervals.length <= 1) return 0;
  return Math.max(0, 1 - coefficientOfVariation(intervals));
}

function defaultTappingResults() {
  return { tapFrequency: 0, avgAmplitude: 0, tapConsistency: 0, tapCount: 0, amplitudeDecremental: 0 };
}

function defaultTargetResults() {
  return { hitCount: 0, avgError: 0, avgReactionTime: 0, consistency: 0, errorConsistency: 0 };
}

function defaultOpenCloseResults() {
  return { cycleCount: 0, motionQuality: 0 };
}

function computeScores(results) {
  const scores = {};

  ["left", "right"].forEach((hand) => {
    const tap = results[hand].tapping || defaultTappingResults();
    const target = results[hand].target || defaultTargetResults();
    const openClose = results[hand].openclose || defaultOpenCloseResults();

    const speed = clamp(
      (tap.tapFrequency / 4) * 40 + (openClose.cycleCount / 8) * 30 + (target.hitCount / 10) * 30,
      0,
      100,
    );
    const accuracy = clamp(
      (1 - Math.min(target.avgError, 0.15) / 0.15) * 45 +
        tap.tapConsistency * 30 +
        (1 - Math.min(target.errorConsistency, 0.05) / 0.05) * 25,
      0,
      100,
    );
    const tapAmplitude = Math.min(1, tap.avgAmplitude / 1.1);
    const tapDecrement = Math.min(1, tap.amplitudeDecremental / 0.3);
    const quality = clamp(tapAmplitude * 40 + openClose.motionQuality * 40 + (1 - tapDecrement) * 20, 0, 100);
    const overall = speed * 0.3 + accuracy * 0.35 + quality * 0.35;

    scores[hand] = {
      speed: safeNumber(speed),
      accuracy: safeNumber(accuracy),
      quality: safeNumber(quality),
      overall: safeNumber(overall),
    };
  });

  return scores;
}

function computeAsymmetry(scores) {
  const right = scores.right?.overall ?? 0;
  const left = scores.left?.overall ?? 0;
  const sum = right + left;
  if (!sum) return 0;
  return (Math.abs(right - left) / sum) * 100;
}

function classifyAsymmetry(ai) {
  if (ai < 10) {
    return {
      level: "good",
      badge: "สมดุลดีมาก",
      text: "มือทั้งสองข้างทำงานได้คล่องแคล่วใกล้เคียงกัน ยอดเยี่ยมมากครับ",
      color: "#10b981",
    };
  }
  if (ai < 20) {
    return {
      level: "normal",
      badge: "ปกติ (มีข้างที่ถนัดกว่าเล็กน้อย)",
      text: "มือข้างหนึ่งทำได้คล่องกว่าเล็กน้อย ซึ่งเป็นเรื่องปกติของคนเราที่มีมือข้างที่ถนัด",
      color: "#0ea5e9",
    };
  }
  if (ai < 35) {
    return {
      level: "warning",
      badge: "ควรเฝ้าระวังและฝึกฝน",
      text: "พบว่ามือข้างหนึ่งทำงานช้ากว่าพอสมควร ควรพยายามใช้มือข้างนั้นบ่อยๆ ในชีวิตประจำวัน",
      color: "#f59e0b",
    };
  }
  return {
    level: "danger",
    badge: "ควรปรึกษาผู้เชี่ยวชาญ",
    text: "มือข้างหนึ่งทำงานได้น้อยกว่าอีกข้างค่อนข้างมาก แนะนำให้ปรึกษานักกายภาพเพื่อรับคำแนะนำที่ถูกต้อง",
    color: "#ef4444",
  };
}

function buildRecommendations(scores, ai) {
  const recommendations = [];
  const weakHand = scores.left.overall < scores.right.overall ? "ซ้าย" : "ขวา";

  if (Math.min(scores.left.quality, scores.right.quality) < 50) {
    recommendations.push("หมั่นกำมือและแบมือบ่อย ๆ หรือหาลูกบอลนุ่ม ๆ มาบีบเล่น เพื่อเพิ่มความแข็งแรงของกล้ามเนื้อมือ");
  }
  if (Math.abs(scores.left.speed - scores.right.speed) > 20) {
    recommendations.push(`ฝึกขยับนิ้วมือ${weakHand}ให้เร็วขึ้น โดยการนำนิ้วโป้งแตะนิ้วชี้ซ้ำ ๆ`);
  }
  if (Math.min(scores.left.accuracy, scores.right.accuracy) < 50) {
    recommendations.push("ฝึกหยิบจับสิ่งของชิ้นเล็ก ๆ เช่น เหรียญ หรือลูกปัด เพื่อเพิ่มความแม่นยำและสายตา");
  }
  if (ai > 30) {
    recommendations.push("แนะนำให้ปรึกษาแพทย์หรือนักกายภาพบำบัด เพื่อรับการประเมินและการดูแลที่เหมาะสม");
  }
  recommendations.push(`พยายามใช้มือ${weakHand}ช่วยหยิบจับของในชีวิตประจำวันให้มากขึ้น เช่น หยิบแก้วน้ำ หรือจับช้อน`);
  recommendations.push("แนะนำให้เข้ามาทดสอบความคล่องของมืออีกครั้งในสัปดาห์หน้า เพื่อดูความก้าวหน้า");

  return recommendations;
}

function interpretDominance(scores, dominantHand, ai) {
  const weakHand = scores.left.overall < scores.right.overall ? "left" : "right";
  const weakHandThai = weakHand === "left" ? "ซ้าย" : "ขวา";
  const strongHandThai = weakHand === "left" ? "ขวา" : "ซ้าย";

  if (ai < 20) {
    return {
      title: "ความถนัดเป็นไปตามธรรมชาติ",
      text: "ความแตกต่างระหว่างมือซ้ายและมือขวาอยู่ในเกณฑ์ที่ปกติและเป็นไปตามธรรมชาติ",
    };
  }

  if (dominantHand !== "unknown" && weakHand !== dominantHand) {
    return {
      title: "สอดคล้องกับมือข้างที่ไม่ถนัด",
      text: `คุณทำคะแนนมือ${strongHandThai}ได้ดีกว่า ซึ่งตรงกับที่คุณแจ้งว่าถนัดมือ${strongHandThai} ถือว่าปกติครับ`,
    };
  }

  if (dominantHand !== "unknown" && weakHand === dominantHand) {
    return {
      title: "ควรเฝ้าระวังพฤติกรรมหลีกเลี่ยงการใช้มือ",
      text: `คุณแจ้งว่าถนัดมือ${weakHandThai} แต่มือ${weakHandThai}กลับทำคะแนนได้น้อยกว่า อาจเป็นเพราะช่วงนี้คุณหลีกเลี่ยงการใช้มือข้างนี้ ควรพยายามกลับมาใช้มือข้างนี้ให้มากขึ้นนะครับ`,
    };
  }

  return {
    title: "ต้องการข้อมูลเพิ่มเติมเพื่อวิเคราะห์",
    text: `มือ${weakHandThai}ทำงานได้น้อยกว่ามือ${strongHandThai} เพื่อความแม่นยำ ควรระบุมือข้างที่ถนัดในหน้าแรกก่อนเริ่มการทดสอบครับ`,
  };
}

function buildReport({ session, scores, rawResults, ai, classification }) {
  const dominance = interpretDominance(scores, session.dominantHand, ai);
  return `
HandMirror AI - Assessment Report
Based on: Digital Aiding 4 Aging Hackathon 2026 - AI Vibe Coding
Session: ${session.participant || "-"}
Assessor: ${session.assessor || "-"}
Dominant hand: ${session.dominantHand}
Date: ${new Date().toLocaleString("th-TH")}

Right hand
- Speed: ${formatScore(scores.right.speed)}
- Accuracy: ${formatScore(scores.right.accuracy)}
- Quality: ${formatScore(scores.right.quality)}
- Overall: ${formatScore(scores.right.overall)}

Left hand
- Speed: ${formatScore(scores.left.speed)}
- Accuracy: ${formatScore(scores.left.accuracy)}
- Quality: ${formatScore(scores.left.quality)}
- Overall: ${formatScore(scores.left.overall)}

Asymmetry Index: ${ai.toFixed(1)}%
Classification: ${classification.badge}
Summary: ${classification.text}
Hackathon interpretation: ${dominance.title}
Interpretation detail: ${dominance.text}

Raw signals
- Finger taps: left ${rawResults.left.tapping?.tapCount ?? 0}, right ${rawResults.right.tapping?.tapCount ?? 0}
- Target hits: left ${rawResults.left.target?.hitCount ?? 0}, right ${rawResults.right.target?.hitCount ?? 0}
- Open-close cycles: left ${rawResults.left.openclose?.cycleCount ?? 0}, right ${rawResults.right.openclose?.cycleCount ?? 0}

Note: Screening support only. This is not a medical diagnosis.
`.trim();
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function safeNumber(value) {
  return Number.isFinite(value) ? value : 0;
}

function formatScore(value) {
  return safeNumber(value).toFixed(1);
}

export default App;
