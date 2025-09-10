import cv2
import numpy as np
import utlis

def evaluate_omr(img, ans, questions=5, choices=5):
    """
    Evaluate one OMR sheet image against the given answer key.
    Returns answers, grading, and score as a dict.
    """
    heightImg, widthImg = 700, 700
    img = cv2.resize(img, (widthImg, heightImg))
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (5, 5), 1)
    imgCanny = cv2.Canny(imgBlur, 10, 70)

    contours, _ = cv2.findContours(imgCanny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rectCon = utlis.rectContour(contours)

    if len(rectCon) < 2:
        return {"error": "Could not detect OMR sheet properly"}

    biggestPoints = utlis.getCornerPoints(rectCon[0])
    gradePoints = utlis.getCornerPoints(rectCon[1])

    if biggestPoints.size == 0 or gradePoints.size == 0:
        return {"error": "Could not detect OMR sheet corners"}

    # Warp OMR area
    biggestPoints = utlis.reorder(biggestPoints)
    pts1 = np.float32(biggestPoints)
    pts2 = np.float32([[0, 0], [widthImg, 0], [0, heightImg], [widthImg, heightImg]])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    imgWarpColored = cv2.warpPerspective(img, matrix, (widthImg, heightImg))

    # Threshold
    imgWarpGray = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2GRAY)
    imgThresh = cv2.threshold(imgWarpGray, 170, 255, cv2.THRESH_BINARY_INV)[1]

    # Split into boxes
    boxes = utlis.splitBoxes(imgThresh)
    myPixelVal = np.zeros((questions, choices))
    countR = countC = 0
    for image in boxes:
        totalPixels = cv2.countNonZero(image)
        myPixelVal[countR][countC] = totalPixels
        countC += 1
        if countC == choices:
            countC = 0
            countR += 1

    # Find user answers
    myIndex = [int(np.argmax(row)) for row in myPixelVal]

    # Map indices (0=A, 1=B, 2=C, 3=D, 4=E)
    letters = ["A", "B", "C", "D", "E"]
    answers_as_letters = [letters[i] for i in myIndex]
    correct_as_letters = [letters[i] for i in ans]

    grading = [1 if ans[x] == myIndex[x] else 0 for x in range(questions)]
    score = int((sum(grading) / questions) * 100)

    return {
        "answers_index": myIndex,
        "answers_letter": answers_as_letters,
        "correct_letter": correct_as_letters,
        "grading": grading,
        "score": score
    }