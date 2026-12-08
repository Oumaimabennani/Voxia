
import { useEffect, useRef, useState } from "react";

import {
  Activity,
  AudioLines,
  Camera,
  CheckCircle2,
  LoaderCircle,
  Mic,
  Play,
  Square,
} from "lucide-react";

import "./LiveAnalysis.css";

const WS_URL = "ws://127.0.0.1:8000/realtime/ws";

const SAMPLE_RATE = 16000;
const AUDIO_WINDOW = SAMPLE_RATE * 4;
const MIN_AUDIO_SAMPLES = SAMPLE_RATE * 0.1;


function toPCM16(samples) {
  const buffer = new ArrayBuffer(samples.length * 2);
  const view = new DataView(buffer);

  for (let i = 0; i < samples.length; i++) {
    const value = Math.max(-1, Math.min(1, samples[i]));

    view.setInt16(
      i * 2,
      value < 0 ? value * 32768 : value * 32767,
      true
    );
  }

  return buffer;
}


function translateExpression(value) {
  const expressions = {
    angry: "Anger",
    disgust: "Disgust",
    fear: "Fear",
    happy: "Joy",
    sad: "Sadness",
    surprise: "Surprise",
    neutral: "Neutral",

    Colere: "Anger",
    Degout: "Disgust",
    Joie: "Joy",
    Peur: "Fear",
    Tristesse: "Sadness",
    Surprise: "Surprise",
    Neutre: "Neutral",
    positive: "Positive",
    negative: "Negative",
    positif: "Positive",
    negatif: "Negative",
  };

  return expressions[value] || value || "Waiting";
}


function concatenateAudio(parts) {
  const totalLength = parts.reduce(
    (total, part) => total + part.length,
    0
  );

  const merged = new Float32Array(totalLength);

  let offset = 0;

  for (const part of parts) {
    merged.set(part, offset);
    offset += part.length;
  }

  return merged;
}


export default function LiveAnalysis() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  const socketRef = useRef(null);
  const streamRef = useRef(null);

  const audioContextRef = useRef(null);
  const processorRef = useRef(null);
  const sourceRef = useRef(null);

  const cameraTimerRef = useRef(null);

  const audioBufferRef = useRef(new Float32Array(0));

  const activeRef = useRef(false);
  const finishingRef = useRef(false);

  const [running, setRunning] = useState(false);
  const [finishing, setFinishing] = useState(false);
  const [completed, setCompleted] = useState(false);

  const [cameraReady, setCameraReady] = useState(false);
  const [microphoneReady, setMicrophoneReady] = useState(false);

  const [error, setError] = useState("");

  const [audioDuration, setAudioDuration] = useState(0);

  const [faceResult, setFaceResult] = useState(null);
  const [audioResult, setAudioResult] = useState(null);
  const [textResult, setTextResult] = useState(null);
  const [fusionResult, setFusionResult] = useState(null);


  // ==========================================
  // SEND DATA TO THE BACKEND
  // ==========================================

  function sendBinary(type, data) {
    const socket = socketRef.current;

    if (!socket || socket.readyState !== WebSocket.OPEN) {
      return false;
    }

    socket.send(JSON.stringify({ type }));
    socket.send(data);

    return true;
  }


  // ==========================================
  // STOP CAMERA TIMER
  // ==========================================

  function stopCameraTimer() {
    if (cameraTimerRef.current !== null) {
      clearInterval(cameraTimerRef.current);
      cameraTimerRef.current = null;
    }
  }


  // ==========================================
  // STOP AUDIO CAPTURE
  // ==========================================

  function stopAudioCapture() {
    if (processorRef.current) {
      processorRef.current.onaudioprocess = null;

      try {
        processorRef.current.disconnect();
      } catch {}

      processorRef.current = null;
    }

    if (sourceRef.current) {
      try {
        sourceRef.current.disconnect();
      } catch {}

      sourceRef.current = null;
    }

    if (audioContextRef.current) {
      const context = audioContextRef.current;

      audioContextRef.current = null;

      if (context.state !== "closed") {
        context.close().catch((error) => {
          console.warn("Fermeture audio :", error);
        });
      }
    }
  }


  // ==========================================
  // RELEASE CAMERA AND MICROPHONE
  // ==========================================

  function stopMedia() {
    activeRef.current = false;

    stopCameraTimer();
    stopAudioCapture();

    const stream = streamRef.current;

    if (stream) {
      stream.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {}
      });

      streamRef.current = null;
    }

    const video = videoRef.current;

    if (video) {
      try {
        video.pause();
        video.srcObject = null;
        video.load();
      } catch {}
    }

    setCameraReady(false);
    setMicrophoneReady(false);
    setAudioDuration(0);
  }


  // ==========================================
  // ENVOI DU DERNIER FRAGMENT AUDIO
  // ==========================================

  function flushRemainingAudio() {
    const remainingAudio = audioBufferRef.current;

    audioBufferRef.current = new Float32Array(0);

    setAudioDuration(0);

    if (remainingAudio.length >= MIN_AUDIO_SAMPLES) {
      sendBinary(
        "audio_chunk",
        toPCM16(remainingAudio)
      );
    }
  }


  // ==========================================
  // CAPTURE CAMERA IMAGES
  // ==========================================

  function startCameraFrames() {
    const canvas = canvasRef.current;
    const video = videoRef.current;

    if (!canvas || !video) {
      throw new Error("Unable to initialize the camera.");
    }

    const context = canvas.getContext("2d");

    if (!context) {
      throw new Error("Unable to initialize the canvas.");
    }

    stopCameraTimer();

    cameraTimerRef.current = setInterval(() => {
      const socket = socketRef.current;

      if (
        !activeRef.current ||
        !socket ||
        socket.readyState !== WebSocket.OPEN ||
        video.readyState < 2
      ) {
        return;
      }

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;

      if (!canvas.width || !canvas.height) {
        return;
      }

      context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
      );

      canvas.toBlob(
        (blob) => {
          if (
            blob &&
            activeRef.current &&
            socketRef.current === socket &&
            socket.readyState === WebSocket.OPEN
          ) {
            sendBinary("video_frame", blob);
          }
        },
        "image/jpeg",
        0.75
      );

    }, 1200);
  }


  // ==========================================
  // START MICROPHONE
  // ==========================================

  async function startMicrophone() {
    const audioContext = new AudioContext();

    audioContextRef.current = audioContext;

    if (audioContext.state === "suspended") {
      await audioContext.resume();
    }

    const stream = streamRef.current;

    if (!stream) {
      throw new Error("Audio and video stream not found.");
    }

    const audioTracks = stream.getAudioTracks();

    if (!audioTracks.length) {
      throw new Error("No microphone available.");
    }

    const audioStream = new MediaStream(audioTracks);

    const source = audioContext.createMediaStreamSource(
      audioStream
    );

    sourceRef.current = source;

    const processor = audioContext.createScriptProcessor(
      4096,
      1,
      1
    );

    processorRef.current = processor;

    processor.onaudioprocess = (event) => {
      if (!activeRef.current) {
        return;
      }

      const input = event.inputBuffer.getChannelData(0);

      const ratio = audioContext.sampleRate / SAMPLE_RATE;

      const outputLength = Math.floor(
        input.length / ratio
      );

      const resampled = new Float32Array(outputLength);

      for (let i = 0; i < outputLength; i++) {
        const position = i * ratio;

        const index = Math.floor(position);

        const fraction = position - index;

        const nextIndex = Math.min(
          index + 1,
          input.length - 1
        );

        resampled[i] =
          input[index] * (1 - fraction) +
          input[nextIndex] * fraction;
      }

      audioBufferRef.current = concatenateAudio([
        audioBufferRef.current,
        resampled,
      ]);

      while (
        audioBufferRef.current.length >= AUDIO_WINDOW
      ) {
        const audioWindow = audioBufferRef.current.slice(
          0,
          AUDIO_WINDOW
        );

        audioBufferRef.current =
          audioBufferRef.current.slice(AUDIO_WINDOW);

        sendBinary(
          "audio_chunk",
          toPCM16(audioWindow)
        );
      }

      setAudioDuration(
        audioBufferRef.current.length / SAMPLE_RATE
      );
    };

    source.connect(processor);
    processor.connect(audioContext.destination);

    setMicrophoneReady(true);
  }


  // ==========================================
  // RECEIVE RESULTS
  // ==========================================

  function handleServerMessage(data) {
    if (data.status === "video_frame_analyzed") {
      if (data.face_analysis?.status === "success") {
        setFaceResult(data.face_analysis);
      }
    }

    if (data.status === "audio_analysis") {
      setAudioResult(data.audio_analysis);
    }

    if (data.status === "text_analysis") {
      if (
        data.text_analysis?.text &&
        data.text_analysis.text.trim()
      ) {
        setTextResult(data.text_analysis);
      }
    }

    if (data.status === "multimodal_analysis") {
      setFusionResult(data.fusion);
    }

    if (data.status === "audio_analysis_error") {
      console.error(
        "Audio error:",
        data.message
      );
    }

    if (data.status === "face_analysis_error") {
      console.warn("No face detected.");
    }

    if (data.status === "error") {
      console.error(
        "Voxia error:",
        data.message
      );
    }


    // ======================================
    // FINAL RESULT
    // ======================================

    if (data.status === "session_complete") {
      const frames = data.face_analysis || [];

      const successfulFrames = frames.filter(
        (frame) => frame.analysis?.status === "success"
      );

      const lastFrame = successfulFrames.length
        ? successfulFrames[successfulFrames.length - 1].analysis
        : null;

      setFaceResult(lastFrame);

      setAudioResult(data.audio_analysis || null);

      setTextResult(data.text_analysis || null);

      setFusionResult(data.fusion || null);

      // Permanently release devices.
      stopMedia();

      setCompleted(true);
      setRunning(false);
      setFinishing(false);

      finishingRef.current = false;

      const socket = socketRef.current;

      socketRef.current = null;

      if (socket) {
        socket.close();
      }
    }
  }


  // ==========================================
  // START ANALYSIS
  // ==========================================

  async function startAnalysis() {
    try {
      setError("");

      setCompleted(false);
      setRunning(false);
      setFinishing(false);

      finishingRef.current = false;
      activeRef.current = false;

      setCameraReady(false);
      setMicrophoneReady(false);

      setFaceResult(null);
      setAudioResult(null);
      setTextResult(null);
      setFusionResult(null);

      audioBufferRef.current = new Float32Array(0);

      setAudioDuration(0);

      stopMedia();

      const socket = new WebSocket(WS_URL);

      socketRef.current = socket;

      const connectionPromise = new Promise((resolve, reject) => {
        socket.onopen = resolve;

        socket.onerror = () => {
          reject(
            new Error("Unable to connect to the Voxia server.")
          );
        };
      });

      socket.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          handleServerMessage(data);
        } catch (error) {
          console.error(error);
          setError("Unreadable server response.");
        }
      };

      socket.onclose = () => {
        if (socketRef.current === socket) {
          socketRef.current = null;
        }

        if (finishingRef.current) {
          stopMedia();

          setError(
            "The connection was interrupted before the analysis finished."
          );

          setFinishing(false);
          finishingRef.current = false;
        }
      };

      await connectionPromise;

      // Request camera and microphone simultaneously.
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: "user",
        },

        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
      });

      streamRef.current = stream;

      // Display the section containing the video.
      setRunning(true);

      await new Promise((resolve) => {
        requestAnimationFrame(() => {
          requestAnimationFrame(resolve);
        });
      });

      const video = videoRef.current;

      if (!video) {
        throw new Error("Camera display not found.");
      }

      video.srcObject = stream;

      await video.play();

      setCameraReady(true);

      await startMicrophone();

      activeRef.current = true;

      startCameraFrames();

    } catch (err) {
      console.error("Live Analysis error:", err);

      stopMedia();

      const socket = socketRef.current;

      socketRef.current = null;

      if (socket) {
        socket.close();
      }

      setRunning(false);
      setFinishing(false);
      setCompleted(false);

      finishingRef.current = false;

      setError(
        err.message || "An error occurred while starting."
      );
    }
  }


  // ==========================================
  // FINISH AND ANALYZE
  // ==========================================

  function finishAnalysis() {
    if (!activeRef.current || finishingRef.current) {
      return;
    }

    activeRef.current = false;
    finishingRef.current = true;

    setRunning(false);
    setFinishing(true);

    // Stop captures before finalizing.
    stopCameraTimer();

    stopAudioCapture();

    // Send the final audio fragment.
    flushRemainingAudio();

    // Immediately release the camera and microphone.
    stopMedia();

    const socket = socketRef.current;

    if (!socket || socket.readyState !== WebSocket.OPEN) {
      setError("Connection to the server lost.");

      setFinishing(false);
      finishingRef.current = false;

      return;
    }

    // Ask the backend to finalize.
    socket.send(
      JSON.stringify({
        type: "finalize",
      })
    );
  }


  // ==========================================
  // CLEAN UP WHEN THE PAGE CLOSES
  // ==========================================

  useEffect(() => {
    return () => {
      activeRef.current = false;
      finishingRef.current = false;

      stopMedia();

      const socket = socketRef.current;

      socketRef.current = null;

      if (socket) {
        socket.close();
      }
    };
  }, []);


  // ==========================================
  // DATA FOR DISPLAY
  // ==========================================

  const faceScores =
    faceResult?.scores ||
    faceResult?.emotions ||
    faceResult?.average_scores ||
    {};

  const audioPrediction =
    audioResult?.predicted_expression ||
    audioResult?.predicted_emotion ||
    audioResult?.prediction ||
    audioResult?.label ||
    "Waiting";

  const transcription =
    textResult?.text ||
    textResult?.transcription ||
    textResult?.transcript ||
    "No transcription available.";

  const sentiment =
    textResult?.sentiment ||
    textResult?.predicted_sentiment ||
    textResult?.sentiment_label ||
    textResult?.label ||
    "Waiting";

  const fusionExpression =
    fusionResult?.predicted_expression ||
    fusionResult?.final_expression ||
    fusionResult?.expression ||
    fusionResult?.prediction ||
    null;


  // ==========================================
  // INTERFACE UTILISATEUR
  // ==========================================

  return (
    <main className="live-page">

      <header className="live-header">
        <div>
          <span className="live-eyebrow">
            VOXIA INTELLIGENCE PLATFORM
          </span>

          <h1>Live Analysis</h1>

          <p>
            Real-time simultaneous analysis of voice and facial expressions.
          </p>
        </div>
      </header>


      {/* PAGE INITIALE */}

      {!running && !finishing && !completed && (
        <section className="live-welcome">

          <div className="live-welcome-icon">
            <Activity size={32} />
          </div>

          <h2>Your analysis starts here</h2>

          <p>
            Enable your camera and microphone to start
            a real-time multimodal analysis.
          </p>

          <button
            className="live-start-button"
            onClick={startAnalysis}
          >
            <Play size={17} />
            Analyze live
          </button>

          <span className="live-private-note">
            Local processing · Your data stays on your machine
          </span>

        </section>
      )}


      {/* CAMERA: VIDEO ALWAYS MOUNTED IN THE DOM */}

      <section
        className="live-recording"
        style={{
          display: running || finishing ? "block" : "none",
        }}
      >

        <div className="live-recording-heading">
          <div>
            <span className="live-section-label">
              MULTIMODAL ANALYSIS
            </span>

            <h2>
              {finishing
                ? "Analysis in progress..."
                  : "Live recording"}
            </h2>
          </div>

          <span
            className={`live-recording-badge ${
              finishing ? "processing" : ""
            }`}
          >
            <span />
            {finishing ? "PROCESSING" : "LIVE"}
          </span>
        </div>


        <div className="live-camera-frame">

          <video
            ref={videoRef}
            autoPlay
            muted
            playsInline
          />

          {!cameraReady && (
            <div className="live-camera-placeholder">
              <Camera size={34} />

              <span>
                {finishing
                  ? "Processing data..."
                  : "Activating camera..."}
              </span>
            </div>
          )}

        </div>


        <canvas
          ref={canvasRef}
          className="live-hidden-canvas"
        />


        <div className="live-device-status">

          <div>
            <Camera size={17} />
            <span>Camera</span>

            <strong>
              {cameraReady ? "Active" : "Stopped"}
            </strong>
          </div>

          <div>
            <Mic size={17} />
            <span>Microphone</span>

            <strong>
              {microphoneReady ? "Active" : "Stopped"}
            </strong>
          </div>

          <div>
            <AudioLines size={17} />
            <span>Audio fragment</span>

            <strong>
              {audioDuration.toFixed(1)} s
            </strong>
          </div>

        </div>


        {running && (
          <button
            className="live-stop-button"
            onClick={finishAnalysis}
          >
            <Square size={16} />
            Finish and analyze
          </button>
        )}


        {finishing && (
          <div className="live-processing">
            <LoaderCircle
              size={19}
              className="live-spin"
            />

            <span>
              Voxia is processing your data...
            </span>
          </div>
        )}

      </section>


      {/* RESULTATS FINAUX */}

      {completed && (
        <section className="live-results">

          <div className="live-complete-heading">

            <div className="live-complete-icon">
              <CheckCircle2 size={24} />
            </div>

            <div>
              <span className="live-section-label">
                SESSION COMPLETED
              </span>

              <h2>Analysis results</h2>

              <p>
                The results of your Voxia session are available.
              </p>
            </div>

          </div>


          {/* CARTES DES RESULTATS */}

          <div className="live-results-grid">

            <article className="live-result-card">
              <div className="live-result-icon">
                <Camera size={20} />
              </div>

              <div className="live-result-copy">
                <span>Facial expression</span>

                <strong>
                  {translateExpression(
                    faceResult?.predicted_expression ||
                    faceResult?.dominant_emotion
                  )}
                </strong>

                <small>Detected facial expression</small>
              </div>
            </article>


            <article className="live-result-card">
              <div className="live-result-icon">
                <AudioLines size={20} />
              </div>

              <div className="live-result-copy">
                <span>Vocal expression</span>

                <strong>
                  {translateExpression(audioPrediction)}
                </strong>

                <small>Expression detected in the voice</small>
              </div>
            </article>


            <article className="live-result-card">
              <div className="live-result-icon">
                <Activity size={20} />
              </div>

              <div className="live-result-copy">
                <span>Text sentiment</span>

                <strong>
                  {sentiment === "Waiting"
                    ? sentiment
                    : translateExpression(sentiment)}
                </strong>

                <small>Sentiment from the recognized text</small>
              </div>
            </article>


            <article className="live-result-card">
              <div className="live-result-icon">
                <CheckCircle2 size={20} />
              </div>

              <div className="live-result-copy">
                <span>Multimodal fusion</span>

                <strong>
                  {fusionExpression
                    ? translateExpression(fusionExpression)
                    : fusionResult
                      ? "Available"
                      : "Not available"}
                </strong>

                <small>
                  Combination of the available results
                </small>
              </div>
            </article>

          </div>


          {/* TRANSCRIPTION */}

          <article className="live-panel">

            <div className="live-panel-heading">
              <AudioLines size={19} />

              <div>
                <h3>Voice transcription</h3>
                <p>Text recognized by Whisper</p>
              </div>
            </div>

            <div className="live-transcription">
              {transcription}
            </div>

          </article>


          {/* FACIAL SCORES */}

          <article className="live-panel">

            <div className="live-panel-heading">
              <Activity size={19} />

              <div>
                <h3>Facial expression scores</h3>

                <p>
                  Facial analysis results
                </p>
              </div>
            </div>


            {Object.keys(faceScores).length > 0 ? (

              <div className="live-score-list">

                {Object.entries(faceScores).map(
                  ([name, value]) => {
                    const score = Number(value);

                    return (
                      <div
                        className="live-score-row"
                        key={name}
                      >

                        <div className="live-score-label">

                          <span>
                            {translateExpression(name)}
                          </span>

                          <strong>
                            {Number.isFinite(score)
                              ? `${score.toFixed(1)}%`
                              : "—"}
                          </strong>

                        </div>

                        <div className="live-score-track">
                          <div
                            className="live-score-fill"
                            style={{
                              width: `${Math.max(
                                0,
                                Math.min(
                                  100,
                                  Number.isFinite(score)
                                    ? score
                                    : 0
                                )
                              )}%`,
                            }}
                          />
                        </div>

                      </div>
                    );
                  }
                )}

              </div>

            ) : (

              <p className="live-empty-inline">
                No facial scores available.
              </p>

            )}

          </article>


          {/* NEW ANALYSIS */}

          <button
            className="live-start-button live-restart-button"
            onClick={startAnalysis}
          >
            <Play size={17} />
            New analysis
          </button>

        </section>
      )}


      {/* ERREURS */}

      {error && (
        <div className="live-error">
          {error}
        </div>
      )}


      <footer className="live-footer">
        VOXIA AI · VERSION 1.0.0 · LOCAL PROCESSING
      </footer>

    </main>
  );
}
