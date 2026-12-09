const clapSettings = {
  micThreshold: 0.025,
  loudClapPeak: 0.20,
  minRingDiameter: 160,
  maxRingDiameter: 1350,
  measurementMs: 80,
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
  previousLevel: 0,
  lastRippleAt: -Infinity,
  ripples: [],
  backgroundHue: null,
  hasPersonMask: false,
  maskCanvas: null,
  maskContext: null,
  maskPixels: null,
  personCanvas: null,
  personContext: null
};

function setup() {
  createCanvas(640, 480);
  pixelDensity(1);

  const s = clapTracker;
  s.button = createButton("Start camera + mic");
  s.button.mousePressed(startClapTracking);
  s.status = createP("Press Start to begin.");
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
      audio: {
        autoGainControl: false,
        noiseSuppression: false,
        echoCancellation: false
      }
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

    s.status.elt.textContent = "Loading hand and background tracking…";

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
      numPoses: 1,
      outputSegmentationMasks: true
    });

    s.button.hide();
    s.status.elt.textContent = "Ready. Start with your hands apart, then clap.";
  } catch (error) {
    if (stream) stream.getTracks().forEach(track => track.stop());
    if (s.micSource) s.micSource.disconnect();
    s.micSource = null;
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
    if (s.pose) {
      readClapMicrophone(now);
      readClapPose(now);
      triggerClapRipple(now);
    }

    drawClapCamera();
  }

  drawClapMarkers();
  drawClapRipples(now);
}

function readClapMicrophone(now) {
  const s = clapTracker;
  const settings = clapSettings;
  s.analyser.getFloatTimeDomainData(s.samples);

  const blockSize = Math.max(1, Math.round(s.audio.sampleRate * 0.005));
  let level = 0;

  for (let end = s.samples.length; end >= blockSize; end -= blockSize) {
    let energy = 0;

    for (let i = end - blockSize; i < end; i++) {
      energy += s.samples[i] * s.samples[i];
    }

    level = Math.max(level, Math.sqrt(energy / blockSize));
  }

  if (s.sound && now - s.sound.time <= settings.measurementMs) {
    s.sound.peak = Math.max(s.sound.peak, level);
  } else if (
    (!s.sound || now - s.sound.time > settings.matchWindowMs) &&
    level >= settings.micThreshold &&
    level > s.previousLevel * 1.35
  ) {
    s.sound = { time: now, peak: level };
  }

  s.previousLevel = Math.max(level, s.previousLevel * 0.75);
}

function readClapPose(now) {
  const s = clapTracker;
  if (s.video.currentTime === s.lastVideoFrame) return;
  s.lastVideoFrame = s.video.currentTime;

  const result = s.pose.detectForVideo(s.video, now);
  const personMask = result.segmentationMasks?.[0];

  try {
    updateClapPersonMask(personMask);
  } finally {
    personMask?.close();
  }

  const points = result.landmarks[0];
  s.hands = [];
  if (!points) return;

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
  } else if (gap < 0.5 && now - s.apartAt < 650) {
    s.closing = {
      ...clapMidpoint(left.center, right.center),
      time: now
    };
    s.apartAt = -Infinity;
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
  const settings = clapSettings;
  if (!s.closing || !s.sound) return;

  const soundAge = now - s.sound.time;
  if (soundAge < settings.measurementMs) return;
  if (soundAge > settings.matchWindowMs) return;
  if (Math.abs(s.closing.time - s.sound.time) > settings.matchWindowMs) return;
  if (now - s.lastRippleAt < settings.cooldownMs) return;

  const clapPeak = s.sound.peak;
  const maxDiameter = map(
    clapPeak,
    settings.micThreshold,
    settings.loudClapPeak,
    settings.minRingDiameter,
    settings.maxRingDiameter,
    true
  );
  const clapHue = random(360);

  s.backgroundHue = clapHue;
  s.ripples.push({
    x: s.closing.x,
    y: s.closing.y,
    time: now,
    strength: constrain(clapPeak * 30, 2, 6),
    maxDiameter,
    hue: clapHue
  });

  s.lastRippleAt = now;
  s.closing = null;
  s.sound = null;
}

function updateClapPersonMask(personMask) {
  const s = clapTracker;
  s.hasPersonMask = Boolean(personMask);
  if (!personMask) return;

  if (!s.maskCanvas) {
    s.maskCanvas = document.createElement("canvas");
    s.maskContext = s.maskCanvas.getContext("2d");
  }

  if (
    !s.maskPixels ||
    s.maskCanvas.width !== personMask.width ||
    s.maskCanvas.height !== personMask.height
  ) {
    s.maskCanvas.width = personMask.width;
    s.maskCanvas.height = personMask.height;
    s.maskPixels = s.maskContext.createImageData(
      personMask.width,
      personMask.height
    );
  }

  const confidence = personMask.getAsFloat32Array();
  const pixels = s.maskPixels.data;

  for (let i = 0; i < confidence.length; i++) {
    const opacity = Math.max(0, Math.min(1, (confidence[i] - 0.35) / 0.35));
    pixels[i * 4 + 3] = opacity * 255;
  }

  s.maskContext.putImageData(s.maskPixels, 0, 0);
}

function drawClapCamera() {
  const s = clapTracker;
  const ctx = drawingContext;
  let cameraFrame = s.video;

  if (s.backgroundHue !== null && s.hasPersonMask) {
    if (!s.personCanvas) {
      s.personCanvas = document.createElement("canvas");
      s.personCanvas.width = width;
      s.personCanvas.height = height;
      s.personContext = s.personCanvas.getContext("2d");
    }

    const person = s.personContext;
    person.clearRect(0, 0, width, height);
    person.drawImage(s.video, 0, 0, width, height);

    person.save();
    person.globalCompositeOperation = "destination-in";
    person.drawImage(s.maskCanvas, 0, 0, width, height);
    person.restore();

    ctx.save();
    ctx.fillStyle = `hsl(${s.backgroundHue}, 70%, 28%)`;
    ctx.fillRect(0, 0, width, height);
    ctx.restore();

    cameraFrame = s.personCanvas;
  }

  ctx.save();
  ctx.translate(width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(cameraFrame, 0, 0, width, height);
  ctx.restore();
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
