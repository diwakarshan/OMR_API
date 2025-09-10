from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
import tempfile
from OMR_Main import evaluate_omr

app = FastAPI(title="OMR API")

# Predefined answer key (modify as per your exam)
ANSWER_KEY = [1, 2, 0, 2, 4]
QUESTIONS = 5
CHOICES = 5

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
