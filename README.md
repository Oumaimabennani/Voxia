# Voxia AI

**A Multimodal AI System for Observable Human Expression Analysis**

Voxia AI is a local multimodal application designed to analyze observable human expressions through audio, text, facial expressions, and video. It combines different AI models to provide individual modality predictions and a fused multimodal result.

## Features

- **Audio Analysis:** Acoustic feature extraction and voice-based expression classification using a trained Support Vector Machine (SVM).
- **Speech Transcription:** Automatic speech recognition using Faster-Whisper.
- **Text Sentiment Analysis:** Text polarity analysis using DistilCamemBERT.
- **Facial Expression Analysis:** Facial expression recognition using DeepFace.
- **Video Analysis:** Analysis of visual expressions from video input.
- **Real-Time Analysis:** Live audio and camera processing.
- **Multimodal Fusion:** Combination of audio, text, and facial analysis results.

## Architecture

Voxia follows a client-server architecture:

- **Frontend:** React and Vite.
- **Backend:** Python and FastAPI.
- **Machine Learning:** Scikit-learn, PyTorch, Transformers, DeepFace, and Faster-Whisper.
- **Communication:** REST API and WebSocket.

## Project Structure

```text
Voxia/
|-- backend/
|   |-- app/
|   |   |-- api/
|   |   |-- core/
|   |   |-- data/
|   |   |-- schemas/
|   |   |-- services/
|   |       |-- audio/
|   |       |-- fusion/
|   |       |-- text/
|   |       |-- vision/
|   |-- main.py
|   |-- requirements.txt
|-- frontend/
|   |-- public/
|   |-- src/
|   |   |-- pages/
|   |   |-- services/
|   |   |-- assets/
|   |-- package.json
|-- models/
|   |-- audio_svm.joblib
|   |-- audio_svm_pca.joblib
|-- datasets/
|-- README.md
```

## Requirements

- Python 3.12
- Node.js and npm
- Git

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Voxia.git
cd Voxia
```

### 2. Set up the backend

Create and activate a Python virtual environment:

```bash
cd backend
python -m venv venv
```

On Windows:

```cmd
venv\Scripts\activate
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

The backend will be available at:

- API: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

### 3. Set up the frontend

Open a second terminal from the project root:

```bash
cd frontend
npm install
npm run dev
```

The frontend will be available at:

http://localhost:5173

## Machine Learning Models

Voxia integrates several models and technologies:

| Component | Technology |
|---|---|
| Voice expression classification | SVM |
| Acoustic feature extraction | Librosa |
| Speech transcription | Faster-Whisper |
| Text sentiment analysis | DistilCamemBERT |
| Facial expression analysis | DeepFace |
| Multimodal integration | Custom fusion logic |

The trained audio model files are stored in the `models/` directory.

## Dataset

The CaFE dataset was used during audio model development and experimentation.

The dataset is not included in this repository. It must be obtained separately if you want to reproduce the model training process.

## Important Note

Voxia estimates observable expression patterns and sentiment indicators from audio, text, and facial signals. Its predictions are computational estimates and should not be interpreted as definitive evidence of a person's actual internal emotional state.

## License

License information will be added when the project license is selected.