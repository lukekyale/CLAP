const clapSettings = {
  micThreshold: 0.06,
  loudClapPeak: 0.65,
  minRingDiameter: 160,
  maxRingDiameter: 1350,
  pointMemoryMs: 200,
  matchWindowMs: 230,
  cooldownMs: 260,
  rippleDurationMs: 950
};

const clapTracker = {
  video: null,
  pose: null,
  audio: null,
  micSource: null,
  analyser: null,
  samples: null,
  button: null,
  status: null,
  lastVideoFrame: -1,
  hands: [],
  offsets: [null, null],
  apartAt: -Infinity,
  closing: null,
  sound: null,
  previousPeak: 0,
  lastRippleAt: -Infinity,
  ripples: []
};

function setup() {
  createCanvas(640, 480);
  pixelDensity(1);

  document.documentElement.style.backgroundColor = "white";

  clapTracker.button = createButton("Start camera + mic");
  clapTracker.button.mousePressed(startClapTracking);
  clapTracker.status = createP("Press Start to begin.");
}

async function startClapTracking() {
  const s = clapTracker;
  s.button.elt.disabled = true;
  s.status.elt.textContent = "Waiting for camera and mic permissions…";
  let stream;

  try {
    s.audio = s.audio || new AudioContext();
    await s.audio.resume();

    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: true
    });

    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.srcObject = stream;
    await video.play();
    s.video = video;

    s.micSource = s.audio.createMediaStreamSource(stream);
    s.analyser = s.audio.createAnalyser();
    s.analyser.fftSize = 4096;
    s.micSource.connect(s.analyser);
    s.samples = new Float32Array(s.analyser.fftSize);

    s.status.elt.textContent = "Loading wrist and fingertip tracking…";

    const cdn = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21";
    const { FilesetResolver, PoseLandmarker } =
      await import(cdn + "/vision_bundle.mjs");
    const files = await FilesetResolver.forVisionTasks(cdn + "/wasm");

    s.pose = await PoseLandmarker.createFromOptions(files, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/" +
          "pose_landmarker/pose_landmarker_lite/float16/1/" +
          "pose_landmarker_lite.task"
      },
      runningMode: "VIDEO",
      numPoses: 1
    });

    s.button.hide();
    s.status.elt.textContent =
      "LETS GET THE BLOOD FLOWING. START WITH YOUR HANDS APART ON CAMERA, AND THEN CLAP. OR GRAB A FRIEND AND HIGH FIVE";
  } catch (error) {
    if (stream) stream.getTracks().forEach(track => track.stop());
    if (s.micSource) s.micSource.disconnect();
    s.video = null;
    s.button.elt.disabled = false;
    s.status.elt.textContent = "Couldn’t start. " + error.message;
  }
}

function draw() {
  const s = clapTracker;
  const now = performance.now();
  background(15);

  if (s.video && s.video.readyState >= 2) {
    push();
    translate(width, 0);
    scale(-1, 1);
    drawingContext.drawImage(s.video, 0, 0, width, height);
    pop();

    if (s.pose) {
      readClapMicrophone(now);
      readClapPose(now);
      triggerClapRipple(now);
    }
  }

  drawClapMarkers();
  drawClapRipples(now);
}

function readClapMicrophone(now) {
  const s = clapTracker;
  s.analyser.getFloatTimeDomainData(s.samples);

  let peak = 0;
  for (const sample of s.samples) {
    peak = Math.max(peak, Math.abs(sample));
  }

  if (peak >= clapSettings.micThreshold && peak > s.previousPeak * 1.35) {
    s.sound = { time: now, peak };
  }

  s.previousPeak = Math.max(peak, s.previousPeak * 0.75);
}

function readClapPose(now) {
  const s = clapTracker;
  if (s.video.currentTime === s.lastVideoFrame) return;
  s.lastVideoFrame = s.video.currentTime;

  const points = s.pose.detectForVideo(s.video, now).landmarks[0];
  s.hands = [];
  if (!points) return;

  // MediaPipe pose landmarks for the wrists and index fingers.
  const left = readClapHand(points[15], points[19], 0, now);
  const right = readClapHand(points[16], points[20], 1, now);
  s.hands = [left, right].filter(Boolean);
  if (!left || !right) return;

  const shoulderSpan = Math.hypot(
    (points[11].x - points[12].x) * width,
    (points[11].y - points[12].y) * height
  );
  if (shoulderSpan < 30) return;

  const gap = Math.hypot(
    left.center.x - right.center.x,
    left.center.y - right.center.y
  ) / shoulderSpan;

  if (gap > 0.8) {
    s.apartAt = now;
    s.closing = null;
  } else if (gap < 0.5 && now - s.apartAt < 650) {
    s.closing = {
      ...clapMidpoint(left.center, right.center),
      time: now
    };
  }
}

function readClapHand(wristPoint, tipPoint, handIndex, now) {
  const s = clapTracker;
  let wrist = clapScreenPoint(wristPoint);
  let tip = clapScreenPoint(tipPoint);

  if (wrist && tip) {
    s.offsets[handIndex] = {
      x: tip.x - wrist.x,
      y: tip.y - wrist.y,
      time: now
    };
  } else {
    const offset = s.offsets[handIndex];
    if (!offset || now - offset.time > clapSettings.pointMemoryMs) return null;

    if (wrist) {
      tip = { x: wrist.x + offset.x, y: wrist.y + offset.y };
    } else if (tip) {
      wrist = { x: tip.x - offset.x, y: tip.y - offset.y };
    }
  }

  if (!wrist || !tip) return null;
  return { wrist, tip, center: clapMidpoint(wrist, tip) };
}

function clapScreenPoint(point) {
  if (!point || point.visibility < 0.3) return null;
  return { x: (1 - point.x) * width, y: point.y * height };
}

function clapMidpoint(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

function triggerClapRipple(now) {
  const s = clapTracker;
  if (!s.closing || !s.sound) return;
  if (now - s.closing.time > clapSettings.matchWindowMs) return;
  if (now - s.sound.time > clapSettings.matchWindowMs) return;
  if (now - s.lastRippleAt < clapSettings.cooldownMs) return;

  const clapPeak = s.sound.peak;
  const maxDiameter = map(
    clapPeak,
    clapSettings.micThreshold,
    clapSettings.loudClapPeak,
    clapSettings.minRingDiameter,
    clapSettings.maxRingDiameter,
    true
  );

  const clapHue = random(360);

  // This CSS color matches the outer ring's HSB color at full opacity.
  document.documentElement.style.backgroundColor =
    `hsl(${clapHue}, 100%, 57.5%)`;

  s.ripples.push({
    x: s.closing.x,
    y: s.closing.y,
    time: now,
    strength: constrain(clapPeak * 8, 2, 6),
    maxDiameter,
    hue: clapHue
  });

  s.lastRippleAt = now;
  s.apartAt = -Infinity;
  s.closing = null;
  s.sound = null;
}

function drawClapMarkers() {
  for (const hand of clapTracker.hands) {
    stroke(100, 245, 255, 130);
    strokeWeight(1);
    line(hand.wrist.x, hand.wrist.y, hand.tip.x, hand.tip.y);

    noStroke();
    fill(100, 245, 255);
    circle(hand.wrist.x, hand.wrist.y, 8);

    fill(255);
    circle(hand.tip.x, hand.tip.y, 8);
  }
}

function drawClapRipples(now) {
  const s = clapTracker;
  const duration = clapSettings.rippleDurationMs;
  s.ripples = s.ripples.filter(ripple => now - ripple.time < duration);

  push();
  colorMode(HSB, 360, 100, 100, 1);
  noFill();

  for (const ripple of s.ripples) {
    const progress = (now - ripple.time) / duration;
    const diameter = progress * ripple.maxDiameter;
    const fade = 1 - progress;

    strokeWeight(ripple.strength);
    stroke(ripple.hue, 85, 100, fade);
    circle(ripple.x, ripple.y, diameter);

    strokeWeight(1);
    stroke(ripple.hue, 40, 100, fade * 0.65);
    circle(ripple.x, ripple.y, Math.max(0, diameter - 26));
  }

  pop();
}
