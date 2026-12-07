# No-reference teeth-flatness detector (CPU). Per video: MediaPipe FaceMesh -> inner-lip polygon -> teeth pixels
# (bright, low saturation) -> detail score = mean Sobel gradient on a width-normalised mouth crop, plus saturated fraction.
# Flat white teeth (the LatentSync defect) = low detail + high saturated fraction. Usage: python teeth_flatness.py out.csv v1.mp4 v2.mp4 ...
import sys, csv, os, numpy as np, cv2, mediapipe as mp
INNER = [78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
fm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path='face_landmarker.task'), running_mode=vision.RunningMode.IMAGE, num_faces=1))   # wget https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
rows = []
for vp in sys.argv[2:]:
    cap = cv2.VideoCapture(vp); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); det, sat, frac, used = [], [], [], 0
    for i in range(0, n, 4):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]; r = fm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        if not r.face_landmarks: continue
        lm = r.face_landmarks[0]; pts = np.array([[lm[j].x * w, lm[j].y * h] for j in INNER], np.int32)
        x0, y0 = pts.min(0); x1, y1 = pts.max(0)
        if (x1 - x0) < 20 or (y1 - y0) < 6: continue
        sc = 128.0 / (x1 - x0); m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [pts], 1)
        pad = 6; crop = f[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]; mc = m[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); mc = cv2.resize(mc, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32); s = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1]
        teeth = (mc > 0) & (g > 150) & (s < 70)
        if teeth.sum() < 40: continue
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3); mag = np.sqrt(gx ** 2 + gy ** 2)
        er = cv2.erode(teeth.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0   # interior only, so the teeth/lip edge does not count as detail
        if er.sum() < 20: continue
        det.append(float(mag[er].mean())); sat.append(float((g[teeth] > 230).mean())); frac.append(float(teeth.sum() / max(1, (mc > 0).sum()))); used += 1
    rows.append(dict(video=os.path.basename(vp), frames_used=used, detail_med=np.median(det) if det else None, detail_p10=np.percentile(det, 10) if det else None,
                     sat230_med=np.median(sat) if sat else None, sat230_p90=np.percentile(sat, 90) if sat else None, teeth_frac_med=np.median(frac) if frac else None))
    print(rows[-1], flush=True)
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
