
const API_BASE_URL = "http://127.0.0.1:8000";

/**
 * Envoie un fichier audio au backend Voxia.
 * Endpoint : POST /audio/analyze
 * Champ multipart : file
 */
export async function analyzeAudio(file) {
  if (!file) {
    throw new Error("Please select an audio file.");
  }

  const formData = new FormData();
  formData.append("file", file);

  let response;

  try {
    response = await fetch(`${API_BASE_URL}/audio/analyze`, {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error(
      "Unable to connect to Voxia backend. Check that FastAPI is running."
    );
  }

  const data = await response.json().catch(() => null);

  if (!response.ok) {
    const detail = data?.detail;
    throw new Error(
      typeof detail === "string"
        ? detail
        : "Audio analysis failed."
    );
  }

  if (data?.status !== "success") {
    throw new Error("The backend returned an unexpected response.");
  }

  return data;
}
