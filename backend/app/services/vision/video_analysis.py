
import cv2
import tempfile
import os

from app.services.vision.face_emotion import analyze_face


def analyze_video_faces(video_path: str, interval_seconds: float = 1.0) -> dict:
    """
    Analyse les expressions faciales d'une vidéo.
    Une image est analysée toutes les interval_seconds secondes.
    """

    if interval_seconds <= 0:
        raise ValueError("L'intervalle doit être supérieur à zéro.")

    if not os.path.isfile(video_path):
        raise FileNotFoundError("Vidéo introuvable.")

    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        raise ValueError("Impossible d'ouvrir la vidéo.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)

    if not fps or fps <= 0 or not total_frames or total_frames <= 0:
        capture.release()
        raise ValueError("Informations vidéo invalides.")

    duration = total_frames / fps
    frame_step = max(1, int(fps * interval_seconds))

    results = []
    frame_index = 0
    analyzed_frames = 0

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            if frame_index % frame_step == 0:
                timestamp = frame_index / fps

                temp_path = None

                try:
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".jpg"
                    ) as temp_file:
                        temp_path = temp_file.name

                    if not cv2.imwrite(temp_path, frame):
                        raise ValueError("Impossible d'enregistrer l'image.")

                    try:
                        face_result = analyze_face(temp_path)
                    except ValueError as error:
                        face_result = {
                            "status": "no_face",
                            "message": str(error)
                        }

                    results.append({
                        "timestamp_seconds": round(timestamp, 2),
                        "frame_number": frame_index,
                        "analysis": face_result
                    })

                    analyzed_frames += 1

                finally:
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)

            frame_index += 1

    finally:
        capture.release()

    detected_faces = sum(
        1 for item in results
        if item["analysis"].get("status") == "success"
    )

    return {
        "status": "success",
        "video_duration_seconds": round(duration, 2),
        "fps": round(fps, 2),
        "interval_seconds": interval_seconds,
        "analyzed_frames": analyzed_frames,
        "frames_with_detected_faces": detected_faces,
        "frames": results
    }
