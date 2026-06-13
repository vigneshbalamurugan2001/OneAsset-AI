from flask import Flask, render_template, request, send_file, redirect, url_for
import numpy as np
import cv2
from PIL import Image
import io
import os

app = Flask(__name__)


def pil_to_cv2(img_pil: Image.Image):
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def compute_saliency_bbox(cv_img):
    try:
        saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
        (success, sal_map) = saliency.computeSaliency(cv_img)
        if not success:
            return None
        sal_map = (sal_map * 255).astype("uint8")
    except Exception:
        return None

    _, thresh = cv2.threshold(sal_map, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return (x, y, x + w, y + h)


def detect_faces(cv_img):
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        rects = [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in faces]
        return rects
    except Exception:
        return []


def union_bbox(bboxes):
    if not bboxes:
        return None
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[2] for b in bboxes)
    y2 = max(b[3] for b in bboxes)
    return (x1, y1, x2, y2)


def crop_for_aspect(cv_img, focus_bbox, target_w, target_h, padding=0.2):
    h, w = cv_img.shape[:2]
    targ_ar = float(target_w) / float(target_h)
    if focus_bbox:
        fx1, fy1, fx2, fy2 = focus_bbox
        cx = (fx1 + fx2) / 2.0
        cy = (fy1 + fy2) / 2.0
        fw = (fx2 - fx1) * (1 + padding)
        fh = (fy2 - fy1) * (1 + padding)

        if fw / max(fh, 1e-6) > targ_ar:
            crop_w = min(fw, w)
            crop_h = crop_w / targ_ar
        else:
            crop_h = min(fh, h)
            crop_w = crop_h * targ_ar

        x1 = int(max(0, cx - crop_w / 2.0))
        y1 = int(max(0, cy - crop_h / 2.0))
        x2 = int(min(w, x1 + crop_w))
        y2 = int(min(h, y1 + crop_h))

        if x2 - x1 < crop_w:
            x1 = max(0, int(x2 - crop_w))
        if y2 - y1 < crop_h:
            y1 = max(0, int(y2 - crop_h))
    else:
        if float(w) / h > targ_ar:
            crop_h = h
            crop_w = int(h * targ_ar)
        else:
            crop_w = w
            crop_h = int(w / targ_ar)
        x1 = int((w - crop_w) // 2)
        y1 = int((h - crop_h) // 2)
        x2 = x1 + int(crop_w)
        y2 = y1 + int(crop_h)

    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process():
    file = request.files.get('image')
    aspect = request.form.get('aspect', '16:9')
    if not file:
        return redirect(url_for('index'))

    img = Image.open(file.stream).convert('RGB')
    cv_img = pil_to_cv2(img)

    faces = detect_faces(cv_img)
    sal_bbox = compute_saliency_bbox(cv_img)
    bboxes = faces.copy()
    if sal_bbox:
        bboxes.append(sal_bbox)
    focus = union_bbox(bboxes)

    try:
        tw, th = [int(x) for x in aspect.split(':')]
    except Exception:
        tw, th = 16, 9

    x1, y1, x2, y2 = crop_for_aspect(cv_img, focus, tw, th)
    crop = cv_img[y1:y2, x1:x2]

    out_w = 900
    out_h = max(1, int(out_w * float(th) / float(tw)))
    out = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)

    _, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return send_file(io.BytesIO(buf.tobytes()), mimetype='image/jpeg')


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
