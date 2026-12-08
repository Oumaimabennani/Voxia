
import os
import tempfile

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.services.vision.face_emotion import analyze_face

router = APIRouter(
    prefix="/vision",
    tags=["Vision Analysis"]
)


@router.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/jpg",
        "image/webp"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format."
        )

    temp_path = None

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Empty image file."
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".jpg"
        ) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name

        result = analyze_face(temp_path)

        return {
            "status": "success",
            "message": "Facial analysis completed successfully",
            "vision": result
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        print(f"Vision analysis error: {error}")
        raise HTTPException(
            status_code=500,
            detail="Facial analysis failed."
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
