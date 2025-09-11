import cv2
import numpy as np

def splitBoxes(img, rows, cols):
    """
    Split an image into a grid of boxes (rows x cols)
    and return a list of individual boxes.
    """
    h = img.shape[0] // rows
    w = img.shape[1] // cols
    boxes = []

    for r in range(rows):
        for c in range(cols):
            box = img[r*h:(r+1)*h, c*w:(c+1)*w]
            boxes.append(box)

    return boxes

def rectContour(contours):
    """
    Filter contours for rectangles and sort by area descending.
    """
    rects = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 50000:  # minimum area threshold
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                rects.append(approx)
    rects = sorted(rects, key=cv2.contourArea, reverse=True)
    return rects

def getCornerPoints(contour):
    """
    Returns the 4 corner points of a contour.
    """
    try:
        pts = contour.reshape(4, 2)
    except:
        pts = np.array([])
    return pts

def reorder(points):
    """
    Reorder corner points: top-left, top-right, bottom-left, bottom-right
    """
    points_new = np.zeros_like(points)
    add = points.sum(1)
    diff = np.diff(points, axis=1)

    points_new[0] = points[np.argmin(add)]   # top-left
    points_new[3] = points[np.argmax(add)]   # bottom-right
    points_new[1] = points[np.argmin(diff)]  # top-right
    points_new[2] = points[np.argmax(diff)]  # bottom-left

    return points_new
