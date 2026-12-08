
const API_URL = "http://127.0.0.1:8000";

export async function analyzeVision(imageFile) {
  if (!imageFile) {
    throw new Error("Please select an image first.");
  }

  const allowedTypes = [
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
  ];

  if (!allowedTypes.includes(imageFile.type)) {
    throw new Error(
      "Unsupported image format. Use JPG, JPEG, PNG or WEBP."
    );
  }

  const formData = new FormData();
  formData.append("file", imageFile);

  try {
    const response = await fetch(`${API_URL}/vision/analyze`, {
      method: "POST",
      body: formData,
    });

    const data = await response.json().catch(() => null);

    if (!response.ok) {
      throw new Error(
        data?.detail || "Vision analysis failed."
      );
    }

    if (!data || data.status !== "success" || !data.vision) {
      throw new Error("Invalid response received from Voxia API.");
    }

    return data.vision;
  } catch (error) {
    if (error instanceof TypeError) {
      throw new Error(
        "Cannot connect to Voxia backend. Make sure the server is running."
      );
    }

    throw error;
  }
}
