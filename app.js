(() => {
  // --- DOM ---
  const indicator = document.getElementById('indicator');
  const statusEl = document.getElementById('status');
  const toggleBtn = document.getElementById('toggle');
  const mlThresholdSlider = document.getElementById('ml-threshold');
  const heuristicSnrSlider = document.getElementById('heuristic-snr');
  const heuristicBarkRatioSlider = document.getElementById('heuristic-bark-ratio');
  const frequencySlider = document.getElementById('frequency');
  const durationSlider = document.getElementById('duration');
  const cooldownSlider = document.getElementById('cooldown');
  const mlThresholdVal = document.getElementById('ml-threshold-val');
  const heuristicSnrVal = document.getElementById('heuristic-snr-val');
  const heuristicBarkRatioVal = document.getElementById('heuristic-bark-ratio-val');
  const frequencyVal = document.getElementById('frequency-val');
  const durationVal = document.getElementById('duration-val');
  const cooldownVal = document.getElementById('cooldown-val');
  const barkCountEl = document.getElementById('bark-count');
  const lastBarkEl = document.getElementById('last-bark');
  const confidenceEl = document.getElementById('confidence');
  const debugOutput = document.getElementById('debug-output');

  // --- App state ---
  let running = false;
  let audioCtx = null;
  let stream = null;
  let analyser = null;
  let loopTimerId = null;
  let deterrentTimer = null;
  let cooldownTimer = null;
  let activeOsc = null;
  let activeGain = null;

  // State machine: loading | calibrating | idle | inferring | deterrent | cooldown
  let state = 'idle';
  let barkCount = 0;
  let lastBarkTime = null;

  // --- YAMNet ---
  let yamnetModel = null;
  let modelLoaded = false;
  // YAMNet class indices for dog sounds
  const YAMNET_DOG = 69;
  const YAMNET_BARK = 70;
  const YAMNET_YIP = 71;
  const YAMNET_HOWL = 72;
  const YAMNET_BOW_WOW = 73;
  const YAMNET_GROWL = 74;
  const YAMNET_TARGET_CLASSES = [YAMNET_DOG, YAMNET_BARK, YAMNET_YIP, YAMNET_HOWL, YAMNET_BOW_WOW, YAMNET_GROWL];
  const YAMNET_SAMPLE_RATE = 16000;
  const YAMNET_WINDOW_SAMPLES = 15600; // ~0.975s at 16kHz

  // --- Audio circular buffer (stores last ~1s of 16kHz mono audio) ---
  const BUFFER_SECONDS = 1.5;
  const BUFFER_SIZE = Math.ceil(YAMNET_SAMPLE_RATE * BUFFER_SECONDS);
  let audioBuffer16k = null; // Float32Array circular buffer
  let bufferWritePos = 0;
  let bufferFilled = false; // true once we've written at least YAMNET_WINDOW_SAMPLES

  // --- Downsampling ---
  let scriptNode = null;
  let downsampleRatio = 1;

  // --- Heuristic pre-filter buffers ---
  let freqDataByte = null;
  let timeData = null;

  // --- Calibration ---
  const CALIBRATION_MS = 3000;
  let calibrationStart = 0;
  let calibrating = false;

  // --- Adaptive noise floor ---
  let noiseFloorEnergy = 0;
  const NOISE_ALPHA = 0.005;
  let noiseFloorInitialized = false;

  // --- Pre-filter state ---
  let prevFreqSnapshot = null;
  let inferenceInProgress = false;

  // --- Slider readers ---
  function getMLThreshold() {
    return parseInt(mlThresholdSlider.value, 10) / 100;
  }
  function getHeuristicSnr() {
    return parseInt(heuristicSnrSlider.value, 10);
  }
  function getHeuristicBarkRatio() {
    return parseInt(heuristicBarkRatioSlider.value, 10) / 100;
  }
  function getDeterrentFrequency() {
    return parseInt(frequencySlider.value, 10);
  }
  function getDeterrentDuration() {
    return parseInt(durationSlider.value, 10);
  }
  function getCooldownMs() {
    return parseInt(cooldownSlider.value, 10);
  }

  // --- Slider display updates ---
  mlThresholdSlider.addEventListener('input', () => {
    mlThresholdVal.textContent = mlThresholdSlider.value + '%';
  });
  heuristicSnrSlider.addEventListener('input', () => {
    heuristicSnrVal.textContent = heuristicSnrSlider.value + 'x';
  });
  heuristicBarkRatioSlider.addEventListener('input', () => {
    heuristicBarkRatioVal.textContent = heuristicBarkRatioSlider.value + '%';
  });
  frequencySlider.addEventListener('input', () => {
    frequencyVal.textContent = Number(frequencySlider.value).toLocaleString() + ' Hz';
  });
  durationSlider.addEventListener('input', () => {
    durationVal.textContent = (getDeterrentDuration() / 1000).toFixed(1) + 's';
  });
  cooldownSlider.addEventListener('input', () => {
    cooldownVal.textContent = (getCooldownMs() / 1000).toFixed(1) + 's';
  });

  // ========================================
  // YAMNet model loading with IndexedDB cache
  // ========================================
  const MODEL_IDB_KEY = 'indexeddb://antibark-yamnet';

  async function loadYAMNet() {
    // Try loading from IndexedDB cache first
    try {
      yamnetModel = await tf.loadGraphModel(MODEL_IDB_KEY);
      modelLoaded = true;
      console.log('YAMNet model loaded from cache');
      return;
    } catch (_) {
      console.log('No cached model, downloading...');
    }

    // Download from server and cache
    try {
      yamnetModel = await tf.loadGraphModel('./model/model.json');
      modelLoaded = true;
      console.log('YAMNet model loaded from network');

      // Cache in IndexedDB for future visits
      try {
        await yamnetModel.save(MODEL_IDB_KEY);
        console.log('YAMNet model cached in IndexedDB');
      } catch (cacheErr) {
        console.warn('Could not cache model:', cacheErr);
      }
    } catch (err) {
      console.error('Failed to load YAMNet model:', err);
      throw new Error('Could not load YAMNet model. Ensure model files are available.');
    }
  }

  // ========================================
  // Audio setup with 16kHz downsampling
  // ========================================
  async function initAudio() {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const source = audioCtx.createMediaStreamSource(stream);

    // AnalyserNode for heuristic pre-filter
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.2;
    source.connect(analyser);

    const binCount = analyser.frequencyBinCount;
    freqDataByte = new Uint8Array(binCount);
    timeData = new Float32Array(analyser.fftSize);
    prevFreqSnapshot = new Float32Array(binCount);

    // Circular buffer for 16kHz audio
    audioBuffer16k = new Float32Array(BUFFER_SIZE);
    bufferWritePos = 0;
    bufferFilled = false;

    // Downsample to 16kHz using ScriptProcessorNode
    // (AudioWorklet would be better but ScriptProcessor is simpler and sufficient)
    downsampleRatio = audioCtx.sampleRate / YAMNET_SAMPLE_RATE;
    const bufSize = 4096;
    scriptNode = audioCtx.createScriptProcessor(bufSize, 1, 1);
    scriptNode.onaudioprocess = (e) => {
      const input = e.inputBuffer.getChannelData(0);
      // Simple linear downsampling
      for (let i = 0; i < input.length; i += downsampleRatio) {
        const idx = Math.floor(i);
        if (idx < input.length) {
          audioBuffer16k[bufferWritePos] = input[idx];
          bufferWritePos = (bufferWritePos + 1) % BUFFER_SIZE;
          if (bufferWritePos === 0) bufferFilled = true;
        }
      }
    };
    source.connect(scriptNode);
    // Connect to destination to keep the processor alive (output is silent)
    const silentGain = audioCtx.createGain();
    silentGain.gain.value = 0;
    scriptNode.connect(silentGain);
    silentGain.connect(audioCtx.destination);
  }

  function stopAudio() {
    if (loopTimerId) { clearInterval(loopTimerId); loopTimerId = null; }
    if (deterrentTimer) { clearTimeout(deterrentTimer); deterrentTimer = null; }
    if (cooldownTimer) { clearTimeout(cooldownTimer); cooldownTimer = null; }
    stopDeterrent();
    if (scriptNode) { scriptNode.disconnect(); scriptNode = null; }
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    if (audioCtx) { audioCtx.close(); audioCtx = null; }
    analyser = null;
    audioBuffer16k = null;
    noiseFloorEnergy = 0;
    noiseFloorInitialized = false;
    prevFreqSnapshot = null;
    inferenceInProgress = false;
    state = 'idle';
    calibrating = false;
  }

  // ========================================
  // Get last N samples from circular buffer
  // ========================================
  function getLastSamples(numSamples) {
    const out = new Float32Array(numSamples);
    let readPos = (bufferWritePos - numSamples + BUFFER_SIZE) % BUFFER_SIZE;
    for (let i = 0; i < numSamples; i++) {
      out[i] = audioBuffer16k[readPos];
      readPos = (readPos + 1) % BUFFER_SIZE;
    }
    return out;
  }

  // ========================================
  // Heuristic pre-filter (cheap, runs every frame)
  // Returns true if the audio is "suspicious enough" to run YAMNet
  // ========================================
  function heuristicPreFilter() {
    analyser.getByteFrequencyData(freqDataByte);
    analyser.getFloatTimeDomainData(timeData);

    // Energy
    let energy = 0;
    for (let i = 0; i < timeData.length; i++) {
      energy += timeData[i] * timeData[i];
    }
    energy /= timeData.length;

    // SNR
    const snr = noiseFloorEnergy > 0 ? energy / noiseFloorEnergy : 0;

    // Spectral flux (onset detection)
    let flux = 0;
    for (let i = 0; i < freqDataByte.length; i++) {
      const diff = freqDataByte[i] - prevFreqSnapshot[i];
      if (diff > 0) flux += diff;
      prevFreqSnapshot[i] = freqDataByte[i];
    }

    // Spectral centroid
    const binWidth = audioCtx.sampleRate / analyser.fftSize;
    let weightedSum = 0;
    let totalMag = 0;
    for (let i = 0; i < freqDataByte.length; i++) {
      const mag = freqDataByte[i];
      weightedSum += (i * binWidth) * mag;
      totalMag += mag;
    }
    const centroid = totalMag === 0 ? 0 : weightedSum / totalMag;

    // Band energy ratio 400-1200 Hz
    const lowBin = Math.round(400 / binWidth);
    const highBin = Math.round(1200 / binWidth);
    let barkEnergy = 0;
    for (let i = lowBin; i <= highBin && i < freqDataByte.length; i++) {
      barkEnergy += freqDataByte[i];
    }
    const barkRatio = totalMag === 0 ? 0 : barkEnergy / totalMag;

    // Update noise floor (only during quiet)
    if (noiseFloorInitialized) {
      if (energy < noiseFloorEnergy * 2) {
        noiseFloorEnergy = noiseFloorEnergy * (1 - NOISE_ALPHA) + energy * NOISE_ALPHA;
      }
    } else {
      noiseFloorEnergy = energy;
      noiseFloorInitialized = true;
    }

    const snrThreshold = getHeuristicSnr();
    const barkRatioThreshold = getHeuristicBarkRatio();

    // Debug
    if (debugOutput && Math.random() < 0.07) {
      debugOutput.textContent =
        'Pre-filter:\n' +
        '  SNR:       ' + snr.toFixed(1) + 'x (thr: ' + snrThreshold + 'x)\n' +
        '  Centroid:  ' + centroid.toFixed(0) + ' Hz\n' +
        '  BarkRatio: ' + (barkRatio * 100).toFixed(1) + '% (thr: ' + (barkRatioThreshold * 100).toFixed(0) + '%)\n' +
        '  Flux:      ' + flux.toFixed(0) + '\n' +
        '  NoiseFlr:  ' + noiseFloorEnergy.toExponential(2) + '\n' +
        '  ML thr:    ' + (getMLThreshold() * 100).toFixed(0) + '%\n' +
        'Model: ' + (modelLoaded ? 'loaded' : 'loading...');
    }

    // Pre-filter gates: must be loud enough and have some bark-band energy
    return snr > snrThreshold && centroid > 400 && centroid < 4000 && barkRatio > barkRatioThreshold;
  }

  // ========================================
  // YAMNet inference
  // ========================================
  async function runYAMNetInference() {
    if (!modelLoaded || inferenceInProgress) return null;
    inferenceInProgress = true;

    try {
      const samples = getLastSamples(YAMNET_WINDOW_SAMPLES);
      const waveformTensor = tf.tensor1d(samples);

      const [scores] = yamnetModel.predict(waveformTensor);
      const scoresData = await scores.array(); // [N][521]

      // Clean up tensors
      waveformTensor.dispose();
      scores.dispose();

      // Find max bark-related score across all frames
      let maxBarkScore = 0;
      let bestClass = -1;
      for (let frame = 0; frame < scoresData.length; frame++) {
        for (const cls of YAMNET_TARGET_CLASSES) {
          if (scoresData[frame][cls] > maxBarkScore) {
            maxBarkScore = scoresData[frame][cls];
            bestClass = cls;
          }
        }
      }

      return { score: maxBarkScore, classIdx: bestClass };
    } catch (err) {
      console.error('YAMNet inference error:', err);
      return null;
    } finally {
      inferenceInProgress = false;
    }
  }

  // ========================================
  // Main analysis loop
  // ========================================
  function analyzeFrame() {
    if (!running || !analyser) return;

    // Calibration phase
    if (calibrating) {
      analyser.getByteFrequencyData(freqDataByte);
      analyser.getFloatTimeDomainData(timeData);
      let energy = 0;
      for (let i = 0; i < timeData.length; i++) energy += timeData[i] * timeData[i];
      energy /= timeData.length;

      if (!noiseFloorInitialized) {
        noiseFloorEnergy = energy;
        noiseFloorInitialized = true;
      } else {
        noiseFloorEnergy = noiseFloorEnergy * 0.95 + energy * 0.05;
      }
      for (let i = 0; i < freqDataByte.length; i++) prevFreqSnapshot[i] = freqDataByte[i];

      const elapsed = Date.now() - calibrationStart;
      const pct = Math.min(100, Math.round((elapsed / CALIBRATION_MS) * 100));
      statusEl.textContent = 'Calibrating... ' + pct + '%';

      if (elapsed >= CALIBRATION_MS) {
        calibrating = false;
        state = 'idle';
        setIndicator('listening');
        statusEl.textContent = 'Listening...';
      }
      return;
    }

    if (state !== 'idle') return;

    // Heuristic pre-filter (runs every frame, very cheap)
    const suspicious = heuristicPreFilter();

    if (suspicious && modelLoaded && !inferenceInProgress && (bufferFilled || bufferWritePos >= YAMNET_WINDOW_SAMPLES)) {
      // Run YAMNet inference (async, won't block the loop)
      state = 'inferring';
      runYAMNetInference().then(result => {
        if (!running) return;

        if (result && result.score >= getMLThreshold()) {
          onBarkDetected(result.score, result.classIdx);
        } else {
          // Not a bark — go back to idle
          state = 'idle';
          if (result && debugOutput) {
            const prev = debugOutput.textContent;
            debugOutput.textContent = prev + '\nLast ML: ' +
              (result.score * 100).toFixed(1) + '% (class ' + result.classIdx + ') — below threshold';
          }
        }
      });
    }
  }

  function startAnalysisLoop() {
    if (loopTimerId) return;
    loopTimerId = setInterval(analyzeFrame, 30); // ~33fps, sufficient for pre-filter
  }

  function stopAnalysisLoop() {
    if (loopTimerId) { clearInterval(loopTimerId); loopTimerId = null; }
  }

  // ========================================
  // Bark event
  // ========================================
  const CLASS_NAMES = { 69: 'Dog', 70: 'Bark', 71: 'Yip', 72: 'Howl', 73: 'Bow-wow', 74: 'Growl' };

  function onBarkDetected(score, classIdx) {
    const deterrentMs = getDeterrentDuration();
    const cooldownMs = getCooldownMs();

    barkCount++;
    lastBarkTime = Date.now();
    barkCountEl.textContent = barkCount;
    lastBarkEl.textContent = 'just now';
    const className = CLASS_NAMES[classIdx] || classIdx;
    confidenceEl.textContent = (score * 100).toFixed(0) + '% (' + className + ')';

    state = 'deterrent';
    setIndicator('bark');
    statusEl.textContent = 'Bark detected!';

    playDeterrent();

    deterrentTimer = setTimeout(() => {
      deterrentTimer = null;
      stopDeterrent();
      state = 'cooldown';
      setIndicator('cooldown');
      statusEl.textContent = 'Cooldown...';

      cooldownTimer = setTimeout(() => {
        cooldownTimer = null;
        if (running) {
          state = 'idle';
          setIndicator('listening');
          statusEl.textContent = 'Listening...';
        }
      }, cooldownMs);
    }, deterrentMs);
  }

  // ========================================
  // Deterrent sound
  // ========================================
  function playDeterrent() {
    if (!audioCtx) return;

    const freq = getDeterrentFrequency();
    const dur = getDeterrentDuration() / 1000;
    const now = audioCtx.currentTime;

    activeGain = audioCtx.createGain();
    activeGain.connect(audioCtx.destination);

    activeGain.gain.setValueAtTime(0, now);
    activeGain.gain.linearRampToValueAtTime(0.8, now + 0.02);
    activeGain.gain.setValueAtTime(0.8, now + dur - 0.02);
    activeGain.gain.linearRampToValueAtTime(0, now + dur);

    activeOsc = audioCtx.createOscillator();
    activeOsc.type = 'sine';
    activeOsc.frequency.value = freq;
    activeOsc.connect(activeGain);
    activeOsc.start(now);
    activeOsc.stop(now + dur);

    activeOsc.onended = () => { activeOsc = null; activeGain = null; };
  }

  function stopDeterrent() {
    try { if (activeOsc) { activeOsc.stop(); activeOsc = null; } } catch (_) {}
    activeGain = null;
  }

  // ========================================
  // UI
  // ========================================
  function setIndicator(s) {
    indicator.className = 'indicator ' + s;
  }

  toggleBtn.addEventListener('click', async () => {
    if (running) {
      running = false;
      stopAnalysisLoop();
      stopAudio();
      setIndicator('off');
      statusEl.textContent = 'Tap Start to begin';
      confidenceEl.textContent = '—';
      toggleBtn.textContent = 'Start Listening';
      toggleBtn.className = 'toggle-btn start';
      if (debugOutput) debugOutput.textContent = '';
    } else {
      try {
        // Load model if not yet loaded
        if (!modelLoaded) {
          setIndicator('calibrating');
          statusEl.textContent = 'Loading ML model...';
          toggleBtn.disabled = true;
          await loadYAMNet();
          toggleBtn.disabled = false;
        }

        await initAudio();
        if (audioCtx.state === 'suspended') await audioCtx.resume();

        running = true;
        calibrating = true;
        calibrationStart = Date.now();
        state = 'calibrating';
        setIndicator('calibrating');
        statusEl.textContent = 'Calibrating... 0%';
        toggleBtn.textContent = 'Stop';
        toggleBtn.className = 'toggle-btn stop';
        startAnalysisLoop();
      } catch (err) {
        setIndicator('off');
        toggleBtn.disabled = false;
        if (err.message && err.message.includes('YAMNet')) {
          statusEl.textContent = err.message;
        } else {
          statusEl.textContent = 'Microphone access denied. Please allow it in browser settings.';
        }
        console.error('Init error:', err);
      }
    }
  });

  // Update "last bark" time display
  setInterval(() => {
    if (lastBarkTime) {
      const seconds = Math.floor((Date.now() - lastBarkTime) / 1000);
      if (seconds < 5) lastBarkEl.textContent = 'just now';
      else if (seconds < 60) lastBarkEl.textContent = seconds + 's ago';
      else lastBarkEl.textContent = Math.floor(seconds / 60) + 'm ago';
    }
  }, 1000);
})();
