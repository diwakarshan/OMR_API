from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
import tempfile
from OMR_Main import evaluate_omr

app = FastAPI(title="OMR API")

# Predefined answer key (modify as per your exam)
ANSWER_KEY = [
    0, 1, 2, 3, 0, 1, 2, 3, 0, 1,
    2, 3, 1, 0, 3, 2, 1, 0, 2, 3,
    0, 2, 1, 3, 0, 1, 3, 2, 0, 1,
    2, 3, 1, 0, 3, 2, 1, 0, 2, 3,
    0, 1, 2, 3, 0, 1, 2, 3, 0, 1,
    2, 3, 1, 0, 3, 2, 1, 0, 2, 3,
    0, 1, 2, 3, 0, 1, 2, 3, 0, 1,
    2, 3, 1, 0, 3, 2, 1, 0, 2, 3,
    0, 1, 2, 3, 0, 1, 2, 3, 0, 1,
    2, 3, 1, 0, 3, 2, 1, 0, 2, 3,
    0, 1, 2, 3, 0, 1, 2, 3, 0, 1,
    2, 3, 1, 0, 3, 2, 1, 0, 2, 3
]
QUESTIONS = 120
CHOICES = 4

@app.post("/evaluate")
async def evaluate(sheet: UploadFile = File(...)):
    # Save uploaded file temporarily
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    tmp.write(await sheet.read())
    tmp.close()

    # Read image
    img = cv2.imread(tmp.name)

    if img is None:
        return {"status": "error", "message": "Invalid image file"}

    # Run OMR evaluation
    result = evaluate_omr(img, ANSWER_KEY, QUESTIONS, CHOICES)

    return {"status": "success", "data": result}
