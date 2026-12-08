
from app.services.vision.face_emotion import analyze_face
import json

image_path = r"C:\Users\asus\Desktop\Voxia\test_face.jpg"

result = analyze_face(image_path)

print(json.dumps(
    result,
    indent=4,
    ensure_ascii=False
))
