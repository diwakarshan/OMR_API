import cv2
import numpy as np
import utlis  # your helper functions

def evaluate_omr(img, answer_key, questions=120, choices=4, cols=6, rows_per_col=20):
    """
    Evaluate a scanned OMR sheet image and return results.
    Works for 120 questions, 4 choices, 6 columns.
    """

    # 1️⃣ Resize sheet for consistency
    heightImg, widthImg = 1400, 1000
    img = cv2.resize(img, (widthImg, heightImg))

    # 2️⃣ Preprocessing for contour detection
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (5, 5), 1)
    imgCanny = cv2.Canny(imgBlur, 10, 70)
    cv2.imwrite("debug_canny.jpg", imgCanny)

    # Extra preprocessing for filled bubbles detection
    _, thresh = cv2.threshold(imgBlur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    cv2.imwrite("debug_preprocessed.jpg", thresh)

    # 3️⃣ Detect outer contour
    contours, _ = cv2.findContours(imgCanny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rectCon = utlis.rectContour(contours)

    if len(rectCon) < 1:
        return {"error": "Could not detect OMR sheet"}

    # 4️⃣ Get sheet corners
    biggestPoints = utlis.getCornerPoints(rectCon[0])
    if biggestPoints.size == 0:
        return {"error": "Could not detect OMR sheet corners"}

    biggestPoints = utlis.reorder(biggestPoints)

    pts1 = np.float32([
        [40, 40],      # top-left
        [960, 40],     # top-right
        [40, 1360],    # bottom-left
        [960, 1360]    # bottom-right
    ])

    pts2 = np.float32([
        [0, 0],
        [widthImg, 0],
        [0, heightImg],
        [widthImg, heightImg]
    ])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    imgWarpColoredFull = cv2.warpPerspective(img, matrix, (widthImg, heightImg))
    cv2.imwrite("debug_warped_full.jpg", imgWarpColoredFull)

    # 6️⃣ Convert full sheet to gray
    imgWarpGrayFull = cv2.cvtColor(imgWarpColoredFull, cv2.COLOR_BGR2GRAY)
    cv2.imwrite("full_gray.jpg", imgWarpGrayFull)

    # 7️⃣ Crop Roll Number area
    roll_x1, roll_y1, roll_x2, roll_y2 = 16, 180, 321, 520
    roll_no_area = imgWarpGrayFull[roll_y1:roll_y2, roll_x1:roll_x2]
    cv2.imwrite("debug_roll_no.jpg", roll_no_area)

    # 8️⃣ Crop ONLY the answer area
    ans_x1, ans_y1, ans_x2, ans_y2 = 30, 520, 980, 1250
    answer_area_gray = imgWarpGrayFull[ans_y1:ans_y2, ans_x1:ans_x2]
    cv2.imwrite("debug_answer_area_gray.jpg", answer_area_gray)

    # 9️⃣ Threshold cropped answer area
    answer_area_thresh = cv2.adaptiveThreshold(
        answer_area_gray, 
        255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 
        15, 
        10
    )
    cv2.imwrite("debug_answer_area_thresh.jpg", answer_area_thresh)

    # 🔟 Split into vertical columns
    col_width = answer_area_thresh.shape[1] // cols
    blocks = [answer_area_thresh[:, i*col_width:(i+1)*col_width] for i in range(cols)]

    # 1️⃣1️⃣ Split each block into rows x choices boxes
    boxes = []
    for block in blocks:
        boxes.extend(utlis.splitBoxes(block, rows_per_col, choices))
        
    # 1️⃣2️⃣ Count non-zero pixels in each box (correct mapping)
    myPixelVal = np.zeros((questions, choices))
    for qn, image in enumerate(boxes):
        totalPixels = cv2.countNonZero(image)
        q_idx = qn // choices   # question number
        c_idx = qn % choices    # choice index
        if q_idx < questions:
            myPixelVal[q_idx][c_idx] = totalPixels

    # 🔍 Debug print for first 5 questions
    for i in range(min(50, questions)):
        print(f"Q{i+1} pixel counts: {myPixelVal[i]}")

    # 1️⃣3️⃣ Detect marked answers
    myIndex = [int(np.argmax(row)) for row in myPixelVal]

    # 1️⃣4️⃣ Map indices to letters
    letters = [chr(65+i) for i in range(choices)]
    answers_as_letters = [letters[i] for i in myIndex]
    correct_as_letters = [letters[i] for i in answer_key]

    # 1️⃣5️⃣ Grading
    grading = [1 if answer_key[x] == myIndex[x] else 0 for x in range(questions)]
    score = int((sum(grading) / questions) * 100)

    return {
        "answers_index": myIndex,
        "answers_letter": answers_as_letters,
        "correct_letter": correct_as_letters,
        "grading": grading,
        "score": score,
    }
