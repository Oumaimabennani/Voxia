import { useEffect, useRef, useState } from "react";
import {
  Activity,
  Camera,
  CheckCircle2,
  FileImage,
  ImagePlus,
  LoaderCircle,
  RefreshCw,
  ScanFace,
  Sparkles,
  Upload,
  X,
  XCircle,
} from "lucide-react";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { analyzeVision } from "../services/visionService";
import "./VisionAnalysis.css";

const ACCEPTED_TYPES = [
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/webp",
];

function formatExpression(expression) {
  if (!expression) return "Unknown";

  return expression.charAt(0).toUpperCase() + expression.slice(1);
}

function formatScore(score) {
  const value = Number(score);

  return Number.isFinite(value) ? `${value.toFixed(2)}%` : "—";
}

export default function VisionAnalysis() {
  const fileInputRef = useRef(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragActive, setDragActive] = useState(false);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl("");
      return undefined;
    }

    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);

    return () => URL.revokeObjectURL(objectUrl);
  }, [selectedFile]);

  const selectImage = (file) => {
    setError("");
    setResult(null);

    if (!file) return;

    if (!ACCEPTED_TYPES.includes(file.type)) {
      setSelectedFile(null);
      setError("Unsupported format. Choose a JPG, JPEG, PNG or WEBP image.");
      return;
    }

    setSelectedFile(file);
  };

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];

    selectImage(file);

    // Allows the same file to be selected again.
    event.target.value = "";
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragActive(false);

    const file = event.dataTransfer.files?.[0];
    selectImage(file);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) {
      setError("Select an image before starting the analysis.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const analysis = await analyzeVision(selectedFile);
      setResult(analysis);
    } catch (err) {
      setError(err.message || "An error occurred during the analysis.");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setResult(null);
    setError("");
    setLoading(false);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const scores = result?.scores || {};

  const chartData = Object.entries(scores)
    .map(([expression, score]) => ({
      expression: formatExpression(expression),
      score: Number(score) || 0,
    }))
    .sort((a, b) => b.score - a.score);

  const topExpressions =
    result?.top_3_expressions?.length > 0
      ? result.top_3_expressions
      : chartData.slice(0, 3).map((item) => ({
          expression: item.expression,
          score: item.score,
        }));

  const faceRegion = result?.face_region;

  return (
    <main className="vision-page">
      <header className="vision-heading">
        <div>
          <div className="vision-eyebrow">
            <ScanFace size={15} />
            <span>VOXIA INTELLIGENCE PLATFORM</span>
          </div>

          <h1>Vision Analysis</h1>

          <p>
            Facial expression analysis from an image using
            the DeepFace model.
          </p>
        </div>

        <div className="vision-model-badge">
          <span className="vision-model-dot" />
          <span>DEEPFACE MODEL</span>
        </div>
      </header>

      <section className="vision-intro">
        <div className="vision-intro-icon">
          <Sparkles size={21} />
        </div>

        <div>
          <h2>Facial expression recognition</h2>
          <p>
            Import an image containing a face to obtain a prediction of
            the visible facial expression and its associated model scores.
          </p>
        </div>
      </section>

      <section className="vision-workspace">
        <div className="vision-upload-panel">
          <div className="vision-section-heading">
            <div>
              <span className="vision-overline">01 / IMAGE INPUT</span>
              <h2>Upload an image</h2>
            </div>

            <FileImage size={20} />
          </div>

          <input
            ref={fileInputRef}
            className="vision-file-input"
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={handleFileChange}
          />

          {!previewUrl ? (
            <div
              className={`vision-dropzone ${
                dragActive ? "vision-dropzone-active" : ""
              }`}
              onDragOver={(event) => {
                event.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
            >
              <div className="vision-upload-icon">
                <Upload size={25} />
              </div>

              <h3>Drop your image here</h3>

              <p>Or click to browse files from your computer</p>

              <span className="vision-format-label">
                JPG · JPEG · PNG · WEBP
              </span>
            </div>
          ) : (
            <div className="vision-preview-container">
              <img
                src={previewUrl}
                alt="Selected image preview"
                className="vision-preview-image"
              />

              <div className="vision-preview-overlay">
                <span>
                  <CheckCircle2 size={15} />
                  Image selected
                </span>

                <button
                  type="button"
                  className="vision-remove-button"
                  onClick={handleReset}
                  aria-label="Remove selected image"
                >
                  <X size={17} />
                </button>
              </div>
            </div>
          )}

          {selectedFile && (
            <div className="vision-file-information">
              <div className="vision-file-icon">
                <FileImage size={18} />
              </div>

              <div className="vision-file-details">
                <strong>{selectedFile.name}</strong>
                <span>
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                </span>
              </div>

              <CheckCircle2
                className="vision-file-check"
                size={18}
              />
            </div>
          )}

          <div className="vision-upload-actions">
            <button
              type="button"
              className="vision-secondary-button"
              onClick={() => fileInputRef.current?.click()}
              disabled={loading}
            >
              <ImagePlus size={17} />
              Choose image
            </button>

            <button
              type="button"
              className="vision-primary-button"
              onClick={handleAnalyze}
              disabled={!selectedFile || loading}
            >
              {loading ? (
                <>
                  <LoaderCircle className="vision-spin" size={17} />
                  Analysing...
                </>
              ) : (
                <>
                  <ScanFace size={17} />
                  Analyze image
                </>
              )}
            </button>
          </div>

          {error && (
            <div className="vision-error-message" role="alert">
              <XCircle size={18} />
              <span>{error}</span>
            </div>
          )}

          <div className="vision-privacy-note">
            <span className="vision-privacy-dot" />
            <span>LOCAL ENVIRONMENT · PRIVATE PROCESSING</span>
          </div>
        </div>

        <div className="vision-result-panel">
          <div className="vision-section-heading">
            <div>
              <span className="vision-overline">02 / ANALYSIS OUTPUT</span>
              <h2>Expression results</h2>
            </div>

            <Activity size={20} />
          </div>

          {!result && !loading && (
            <div className="vision-empty-state">
              <div className="vision-empty-icon">
                <Camera size={27} />
              </div>

              <h3>Waiting for an image</h3>

              <p>
                Your analysis results will appear here after you upload
                an image and start the analysis.
              </p>
            </div>
          )}

          {loading && (
            <div className="vision-loading-state">
              <LoaderCircle className="vision-spin" size={34} />
              <h3>Analysing facial expression</h3>
              <p>DeepFace is processing the selected image...</p>
            </div>
          )}

          {result && !loading && (
            <div className="vision-results">
              <div className="vision-prediction-card">
                <div className="vision-prediction-top">
                  <span>DOMINANT PREDICTED EXPRESSION</span>
                  <CheckCircle2 size={18} />
                </div>

                <h3>
                  {formatExpression(result.predicted_expression)}
                </h3>

                <p>
                  Highest expression score returned by the model
                </p>
              </div>

              <div className="vision-top-expressions">
                <div className="vision-subheading">
                  <h3>Top 3 expressions</h3>
                  <span>MODEL OUTPUT</span>
                </div>

                {topExpressions.map((item, index) => (
                  <div
                    className="vision-expression-row"
                    key={`${item.expression}-${index}`}
                  >
                    <span className="vision-expression-rank">
                      0{index + 1}
                    </span>

                    <span className="vision-expression-name">
                      {formatExpression(item.expression)}
                    </span>

                    <strong>
                      {formatScore(item.score)}
                    </strong>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </section>

      {result && !loading && (
        <>
          <section className="vision-chart-panel">
            <div className="vision-section-heading">
              <div>
                <span className="vision-overline">03 / SCORE DISTRIBUTION</span>
                <h2>Expression scores</h2>
              </div>

              <span className="vision-chart-unit">SCORE (%)</span>
            </div>

            <div className="vision-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  layout="vertical"
                  margin={{
                    top: 8,
                    right: 30,
                    left: 12,
                    bottom: 8,
                  }}
                >
                  <CartesianGrid
                    stroke="#e9e2da"
                    horizontal={false}
                    strokeDasharray="3 3"
                  />

                  <XAxis
                    type="number"
                    domain={[0, 100]}
                    tick={{ fill: "#85796f", fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />

                  <YAxis
                    type="category"
                    dataKey="expression"
                    width={90}
                    tick={{ fill: "#655950", fontSize: 12 }}
                    axisLine={false}
                    tickLine={false}
                  />

                  <Tooltip
                    cursor={{ fill: "#f1ece6" }}
                    formatter={(value) => [
                      `${Number(value).toFixed(2)}%`,
                      "Score",
                    ]}
                    contentStyle={{
                      border: "1px solid #e7ded5",
                      borderRadius: "10px",
                      fontSize: "12px",
                    }}
                  />

                  <Bar
                    dataKey="score"
                    fill="#813d4b"
                    radius={[0, 5, 5, 0]}
                    barSize={17}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <p className="vision-chart-disclaimer">
              Scores are model outputs and should not be interpreted as
              calibrated probabilities.
            </p>
          </section>

          <section className="vision-details-grid">
            <div className="vision-detail-card">
              <span className="vision-overline">MODEL INFORMATION</span>
              <h3>{result.model || "DeepFace"}</h3>
              <p>Facial expression analysis model</p>
            </div>

            <div className="vision-detail-card">
              <span className="vision-overline">FACE DETECTION</span>
              <h3>
                {faceRegion ? "Face detected" : "Detection completed"}
              </h3>
              <p>
                {faceRegion
                  ? `Position: x ${faceRegion.x}, y ${faceRegion.y}`
                  : "Face region information is not available."}
              </p>
            </div>

            <div className="vision-detail-card">
              <span className="vision-overline">FACE REGION</span>
              <h3>
                {faceRegion
                  ? `${faceRegion.w} × ${faceRegion.h}`
                  : "Not available"}
              </h3>
              <p>Detected face dimensions in pixels</p>
            </div>
          </section>

          <div className="vision-result-actions">
            <button
              type="button"
              className="vision-secondary-button"
              onClick={handleReset}
            >
              <RefreshCw size={16} />
              New analysis
            </button>
          </div>

          <p className="vision-interpretation-note">
            <strong>Important:</strong> Voxia estimates visible facial
            expression patterns from an image. These predictions do not
            establish a person's actual emotional state.
          </p>
        </>
      )}
    </main>
  );
}