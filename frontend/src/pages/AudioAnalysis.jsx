import { useRef, useState } from "react";

import {
  Activity,
  AudioLines,
  BrainCircuit,
  CheckCircle2,
  FileAudio,
  LoaderCircle,
  MessageCircle,
  RefreshCw,
  Upload,
  XCircle,
} from "lucide-react";

import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { analyzeAudio } from "../services/audioService";
import "./AudioAnalysis.css";

const emotionLabels = {
  Colere: "Anger",
  Degout: "Disgust",
  Joie: "Joy",
  Neutre: "Neutral",
  Peur: "Fear",
  Surprise: "Surprise",
  Tristesse: "Sadness",
  angry: "Anger",
  disgust: "Disgust",
  happy: "Joy",
  neutral: "Neutral",
  fear: "Fear",
  sad: "Sadness",
};

function getEmotion(value) {
  if (!value) return "Not available";
  return emotionLabels[value] || value;
}

function getFirstValue(object, keys) {
  for (const key of keys) {
    const value = object?.[key];

    if (typeof value === "string" && value.trim()) {
      return value;
    }
  }

  return "";
}

function getAgreementLabel(value) {
  const labels = {
    divergent_signals: "Divergent signals",
    agreement: "Signals in agreement",
    aligned: "Signals in agreement",
    partial_agreement: "Partial agreement",
  };

  return labels[value] || value || "Not available";
}

function FeatureChart({ features }) {
  const data = Array.isArray(features)
    ? features.map((value, index) => ({
        name: `F${index + 1}`,
        value: Number(value),
      }))
    : Object.entries(features || {})
        .filter(
          ([, value]) =>
            typeof value === "number" &&
            Number.isFinite(value)
        )
        .map(([name, value]) => ({
          name,
          value,
        }));

  if (!data.length) {
    return (
      <div className="audio-empty-chart">
        No acoustic information is available.
      </div>
    );
  }

  return (
    <div className="audio-chart">
      <ResponsiveContainer width="100%" height={280}>
        <AreaChart
          data={data}
          margin={{
            top: 12,
            right: 12,
            left: -16,
            bottom: 4,
          }}
        >
          <defs>
            <linearGradient
              id="featureGradient"
              x1="0"
              y1="0"
              x2="0"
              y2="1"
            >
              <stop
                offset="0%"
                stopColor="#813D4B"
                stopOpacity={0.24}
              />
              <stop
                offset="100%"
                stopColor="#813D4B"
                stopOpacity={0.015}
              />
            </linearGradient>
          </defs>

          <CartesianGrid
            stroke="#E9E2DA"
            strokeDasharray="3 5"
            vertical={false}
          />

          <XAxis
            dataKey="name"
            stroke="#93877F"
            tick={{
              fontSize: 10,
              fill: "#81766E",
            }}
            axisLine={false}
            tickLine={false}
            interval="preserveStartEnd"
          />

          <YAxis
            stroke="#93877F"
            tick={{
              fontSize: 10,
              fill: "#81766E",
            }}
            axisLine={false}
            tickLine={false}
          />

          <Tooltip
            contentStyle={{
              background: "#FFFDFA",
              border: "1px solid #E7DED5",
              borderRadius: 8,
              color: "#292522",
              fontSize: 12,
              boxShadow: "0 8px 24px rgba(41, 37, 34, 0.08)",
            }}
            labelStyle={{
              color: "#813D4B",
              fontWeight: 700,
              marginBottom: 4,
            }}
          />

          <Area
            type="monotone"
            dataKey="value"
            stroke="#813D4B"
            strokeWidth={2}
            fill="url(#featureGradient)"
            activeDot={{
              r: 4,
              fill: "#813D4B",
              stroke: "#FFFDFA",
              strokeWidth: 2,
            }}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

function ResultCard({
  icon: Icon,
  title,
  value,
  description,
  index,
}) {
  return (
    <article className="audio-result-card">
      <div className="audio-result-card-top">
        <span className="audio-result-index">
          0{index}
        </span>

        <div className="audio-result-icon">
          <Icon size={19} strokeWidth={1.7} />
        </div>
      </div>

      <span className="audio-result-title">
        {title}
      </span>

      <strong className="audio-result-value">
        {value || "Not available"}
      </strong>

      <span className="audio-result-description">
        {description}
      </span>
    </article>
  );
}

export default function AudioAnalysis() {
  const inputRef = useRef(null);

  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  const selectFile = (selectedFile) => {
    if (!selectedFile) return;

    const allowedExtensions = /\.(wav|mp3|mp4|webm|ogg)$/i;

    if (
      !selectedFile.type.startsWith("audio/") &&
      !allowedExtensions.test(selectedFile.name)
    ) {
      setError(
        "Please select a supported audio file (WAV, MP3, MP4, WebM or OGG)."
      );
      return;
    }

    setFile(selectedFile);
    setResult(null);
    setError("");
  };

  const handleAnalyze = async () => {
    if (!file || loading) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const data = await analyzeAudio(file);
      setResult(data);
    } catch (err) {
      setError(
        err.message ||
          "We could not analyze this recording. Please try again."
      );
    } finally {
      setLoading(false);
    }
  };

  const audioEmotion = getFirstValue(
    result?.audio_emotion,
    [
      "predicted_expression",
      "emotion",
      "predicted_emotion",
      "prediction",
      "label",
    ]
  );

  const sentiment = getFirstValue(
    result?.sentiment,
    [
      "sentiment",
      "label",
      "predicted_sentiment",
      "rating",
    ]
  );

  const fusion = getFirstValue(
    result?.fusion,
    [
      "audio_expression",
      "final_emotion",
      "predicted_expression",
      "emotion",
      "label",
    ]
  );

  const agreement = result?.fusion?.agreement || "";
  const textPolarity = result?.fusion?.text_polarity || "";

  const transcription =
    typeof result?.transcription === "string"
      ? result.transcription
      : result?.transcription?.text || "";

  const featureCount = Array.isArray(result?.features)
    ? result.features.length
    : Object.keys(result?.features || {}).length;

  const hasDivergentSignals =
    agreement === "divergent_signals";

  return (
    <main className="audio-page">
      <header className="audio-page-heading">
        <div className="audio-heading-copy">
          <div className="eyebrow">
            <span className="eyebrow-line" />
            WORKSPACE / VOICE
          </div>

          <h1>Audio analysis</h1>

          <p className="page-description">
            Explore vocal expression, speech patterns and the
            sentiment conveyed through spoken words.
          </p>
        </div>

        <div className="audio-local-badge">
          <span className="environment-dot" />
          PRIVATE ANALYSIS
        </div>
      </header>

      <section className="audio-upload-panel">
        <div className="audio-section-heading">
          <div>
            <span className="section-kicker">
              01 — YOUR RECORDING
            </span>

            <h2>Listen beyond the words.</h2>

            <p>
              Upload an audio recording to explore its vocal
              characteristics and spoken content.
            </p>
          </div>

          <div className="audio-heading-icon">
            <AudioLines size={23} strokeWidth={1.5} />
          </div>
        </div>

        <div
          className={`audio-dropzone ${
            dragging ? "dragging" : ""
          }`}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            selectFile(event.dataTransfer.files?.[0]);
          }}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".wav,.mp3,.mp4,.webm,.ogg,audio/*"
            hidden
            onChange={(event) => {
              selectFile(event.target.files?.[0]);
              event.target.value = "";
            }}
          />

          <div className="audio-upload-icon">
            <Upload size={24} strokeWidth={1.5} />
          </div>

          <strong>
            Drop your recording here
          </strong>

          <span>
            Drag and drop your audio file, or browse your computer
          </span>

          <button
            className="secondary-button"
            type="button"
            onClick={() => inputRef.current?.click()}
          >
            Browse files
          </button>

          <small>
            WAV · MP3 · MP4 · WebM · OGG
          </small>
        </div>

        {file && (
          <div className="audio-selected-file">
            <div className="audio-file-icon">
              <FileAudio size={20} strokeWidth={1.6} />
            </div>

            <div className="audio-file-info">
              <strong>{file.name}</strong>

              <span>
                {(file.size / (1024 * 1024)).toFixed(2)} MB
              </span>
            </div>

            <button
              className="audio-remove-file"
              type="button"
              aria-label="Remove selected file"
              onClick={() => {
                setFile(null);
                setResult(null);
                setError("");
              }}
            >
              <XCircle size={18} />
            </button>
          </div>
        )}

        {error && (
          <div className="audio-error" role="alert">
            <XCircle size={17} />
            <span>{error}</span>
          </div>
        )}

        <div className="audio-upload-actions">
          <button
            className="primary-button"
            type="button"
            disabled={!file || loading}
            onClick={handleAnalyze}
          >
            {loading ? (
              <>
                <LoaderCircle
                  className="audio-spinner"
                  size={17}
                />
                Analyzing recording...
              </>
            ) : (
              <>
                <Activity size={17} />
                Analyze recording
              </>
            )}
          </button>

          {result && (
            <button
              className="secondary-button"
              type="button"
              onClick={() => {
                setResult(null);
                setError("");
              }}
            >
              <RefreshCw size={15} />
              Clear results
            </button>
          )}
        </div>

        <div className="audio-privacy-note">
          <span className="privacy-dot" />
          Your recording is processed by your local Voxia instance.
        </div>
      </section>

      {loading && (
        <div className="audio-processing">
          <LoaderCircle
            className="audio-spinner"
            size={23}
          />

          <div>
            <strong>Reading your voice</strong>

            <span>
              Analyzing vocal characteristics and recognizing spoken words.
            </span>
          </div>
        </div>
      )}

      {result && (
        <section className="audio-results">
          <div className="audio-results-heading">
            <div>
              <span className="section-kicker">
                02 — ANALYSIS REPORT
              </span>

              <h2>Your voice, interpreted.</h2>

              <p>
                <CheckCircle2
                  size={15}
                  className="audio-success-icon"
                />
                Analysis completed successfully.
              </p>
            </div>

            <span className="audio-success-label">
              <span />
              COMPLETED
            </span>
          </div>

          <div className="audio-results-grid">
            <ResultCard
              index={1}
              icon={AudioLines}
              title="Vocal expression"
              value={getEmotion(audioEmotion)}
              description="Expression predicted from vocal signals"
            />

            <ResultCard
              index={2}
              icon={MessageCircle}
              title="Text sentiment"
              value={sentiment || "Not available"}
              description="Sentiment predicted from recognized words"
            />

            <ResultCard
              index={3}
              icon={BrainCircuit}
              title="Combined interpretation"
              value={
                fusion
                  ? getEmotion(fusion)
                  : getAgreementLabel(agreement)
              }
              description="Combined view of voice and text signals"
            />
          </div>

          {result?.fusion && (
            <section className="audio-output-panel">
              <div className="audio-section-heading">
                <div>
                  <span className="section-kicker">
                    03 — SIGNAL COMPARISON
                  </span>

                  <h2>Voice meets language.</h2>

                  <p>
                    Compare the expression predicted from your voice
                    with the sentiment predicted from your words.
                  </p>
                </div>
              </div>

              <div className="audio-fusion-details">
                <div className="audio-comparison-item">
                  <span>VOCAL EXPRESSION</span>
                  <strong>{getEmotion(audioEmotion)}</strong>
                </div>

                <div className="audio-comparison-item">
                  <span>TEXT SENTIMENT</span>
                  <strong>
                    {textPolarity
                      ? textPolarity.charAt(0).toUpperCase() +
                        textPolarity.slice(1)
                      : sentiment || "Not available"}
                  </strong>
                </div>

                <div className="audio-comparison-item">
                  <span>COMPARISON</span>
                  <strong>{getAgreementLabel(agreement)}</strong>
                </div>

                {hasDivergentSignals && (
                  <p className="audio-divergent-note">
                    The vocal expression and text sentiment show
                    different signals. This difference is part of
                    the analysis, not necessarily an error.
                  </p>
                )}
              </div>
            </section>
          )}

          <section className="audio-output-panel">
            <div className="audio-section-heading">
              <div>
                <span className="section-kicker">
                  04 — SPEECH RECOGNITION
                </span>

                <h2>What was said.</h2>

                <p>
                  The words recognized in your recording.
                </p>
              </div>

              <div className="audio-heading-icon audio-heading-icon-small">
                <MessageCircle size={19} />
              </div>
            </div>

            <div className="audio-transcription">
              {transcription ||
                "No speech could be transcribed from this recording."}
            </div>
          </section>

          <section className="audio-output-panel">
            <div className="audio-section-heading">
              <div>
                <span className="section-kicker">
                  05 — VOICE CHARACTERISTICS
                </span>

                <h2>The acoustic profile.</h2>

                <p>
                  A visual overview of the numerical characteristics
                  extracted from your recording.
                </p>
              </div>

              <span className="audio-feature-count">
                {featureCount} FEATURES
              </span>
            </div>

            <FeatureChart features={result.features} />

            <p className="audio-chart-caption">
              Each point represents an extracted acoustic feature.
              The chart displays feature values, not emotion probabilities.
            </p>
          </section>

          <p className="audio-disclaimer">
            Voxia estimates observable vocal and linguistic expression
            patterns. These predictions do not establish a person's
            actual emotional state.
          </p>
        </section>
      )}
    </main>
  );
}