import cv2
import pytesseract
import json
import time
import re
import numpy as np


def capture_image(filename="label.jpg"):
    cap = cv2.VideoCapture("http://10.223.169.37:8080/video")
    time.sleep(2)

    ret, frame = cap.read()
    if ret:
        cv2.imwrite(filename, frame)
        print(f"[INFO] Image saved as {filename}")
    else:
        print("[ERROR] Capture failed")

    cap.release()
    return filename


def preprocess_image(input_file):
    img = cv2.imread(input_file)

    # Resize for better OCR
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Noise removal
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    # Sharpening
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel)

    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        sharp, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15, 3
    )

    cv2.imwrite("processed_label.jpg", thresh)
    print("[INFO] Preprocessed image saved")

    return img, thresh


def extract_text_with_boxes(original, processed):
    custom_config = r'--oem 3 --psm 6'

    data = pytesseract.image_to_data(
        processed,
        config=custom_config,
        output_type=pytesseract.Output.DICT
    )

    extracted_text = ""

    for i in range(len(data["text"])):
        text = data["text"][i]
        conf = int(data["conf"][i])

        if conf > 30 and text.strip() != "":
            x, y, w, h = (
                data["left"][i],
                data["top"][i],
                data["width"][i],
                data["height"][i]
            )

            extracted_text += text + " "

           
            cv2.rectangle(original, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(original, text, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imwrite("output_with_boxes.jpg", original)
    print("[INFO] Output image with bounding boxes saved")

    return extracted_text


def extract_fields(text):
    data = {}

    print("\n[DEBUG] RAW TEXT:\n", text)

    # MRP detection (₹ or Rs)
    mrp = re.search(r'(₹\s*\d+\.?\d*|RS\.?\s*\d+\.?\d*)', text, re.IGNORECASE)

    # Dates
    mfg = re.search(r'(MFG[:\s]*\d{2}/\d{2}/\d{2,4})', text, re.IGNORECASE)
    exp = re.search(r'(EXP[:\s]*\d{2}/\d{2}/\d{2,4})', text, re.IGNORECASE)

    # Batch
    batch = re.search(r'(BATCH[:\s]*[A-Z0-9]+)', text, re.IGNORECASE)

    if mrp:
        data["MRP"] = mrp.group()

    if mfg:
        data["MFG Date"] = mfg.group()

    if exp:
        data["Expiry Date"] = exp.group()

    if batch:
        data["Batch No"] = batch.group()

    if not data:
        data["Note"] = "No structured fields found"

    print("[INFO] Extracted Data:", data)
    return data


def save_json(data, filename="output.json"):
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)

    print(f"[INFO] Saved JSON to {filename}")


if __name__ == "__main__":
    img_file = capture_image()

    original, processed = preprocess_image(img_file)

    text = extract_text_with_boxes(original, processed)

    print("\n------ Extracted Text ------\n", text)

    fields = extract_fields(text)

    save_json(fields)