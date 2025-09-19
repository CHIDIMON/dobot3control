import cv2, mediapipe as mp, numpy as np, os, csv
from datetime import datetime
from collections import defaultdict

# ===== CONFIG =====
SAVE_DIR = "face_dataset"
BURST_SAMPLES = 50
ALLOWED = ["UP","DOWN","LEFT","RIGHT","NEUTRAL"]

# เลือก landmark สำคัญจาก FaceMesh
KEY_IDX = {
    "nose": 1,        # จมูกกลาง
    "left_eye": 33,   # ตาซ้าย
    "right_eye": 263, # ตาขวา
    "mouth": 13,      # ปากบน
    "chin": 152       # คาง
}

FEAT = [
    "dx_left_eye","dy_left_eye","dx_right_eye","dy_right_eye",
    "dx_mouth","dy_mouth","dx_chin","dy_chin",
    "mouth_open","eye_dist"
]

# ===== Helper =====
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def csv_path(lbl): return os.path.join(SAVE_DIR, f"{lbl}.csv")

def append(csvfp, row, header=None):
    new = not os.path.isfile(csvfp)
    with open(csvfp,"a",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        if new and header: w.writerow(header)
        w.writerow(row)

# ===== Feature Extractor =====
def feats(landmarks, w, h):
    pts = np.array([(lm.x, lm.y) for lm in landmarks])
    # normalize: ใช้จมูกเป็น origin + scale ด้วยระยะตาซ้าย-ขวา
    nose = pts[KEY_IDX["nose"]]
    scale = np.linalg.norm(pts[KEY_IDX["left_eye"]] - pts[KEY_IDX["right_eye"]]) + 1e-9
    ptsn = (pts - nose) / scale

    le = ptsn[KEY_IDX["left_eye"]]
    re = ptsn[KEY_IDX["right_eye"]]
    mo = ptsn[KEY_IDX["mouth"]]
    ch = ptsn[KEY_IDX["chin"]]

    mouth_open = np.linalg.norm(mo - nose)
    eye_dist   = np.linalg.norm(le - re)

    f = [*le, *re, *mo, *ch, mouth_open, eye_dist]
    return np.asarray(f, np.float32)

# ===== Main =====
def main():
    ensure_dir(SAVE_DIR)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("Cannot open camera")

    face = mp.solutions.face_mesh.FaceMesh(max_num_faces=1)
    draw = mp.solutions.drawing_utils

    label="NEUTRAL"
    saved=defaultdict(int)
    burst=0
    header=FEAT+["label","t"]

    while True:
        ok,frm=cap.read()
        if not ok: continue
        frm=cv2.flip(frm,1)
        rgb=cv2.cvtColor(frm,cv2.COLOR_BGR2RGB)
        res=face.process(rgb)

        f=None
        if res.multi_face_landmarks:
            lms=res.multi_face_landmarks[0].landmark
            f=feats(lms, frm.shape[1], frm.shape[0])
            draw.draw_landmarks(frm,res.multi_face_landmarks[0],
                                mp.solutions.face_mesh.FACEMESH_TESSELATION)

        # ===== Save Burst =====
        if burst>0 and f is not None:
            append(csv_path(label), f.tolist()+[label, datetime.now().isoformat()], header)
            saved[label]+=1; burst-=1

        # ===== HUD (ด้านบน) =====
        H,W=frm.shape[:2]
        cv2.rectangle(frm,(0,0),(W,80),(0,0,0),-1)
        cv2.putText(frm,f"Label: {label} | S=save  J=burst({BURST_SAMPLES})  ESC=quit",
                    (10,25),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
        cv2.putText(frm,f"Saved: {dict(saved)}  Burst left: {burst}",
                    (10,60),cv2.FONT_HERSHEY_SIMPLEX,0.55,(200,200,255),1)

        # ===== Overlay label ตรงกลางใหญ่ ๆ =====
        cv2.putText(frm, label, (W//2-120, H//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 3, (0,255,0), 5)

        cv2.imshow("Face Collector",frm)

        # ===== Keyboard Control =====
        k=cv2.waitKey(1)&0xFF
        if k!=255:  # debug แสดงปุ่มที่กด
            print("Pressed:", k)

        if k in (27, ord('q'), ord('Q')): break
        if k in (ord('s'), ord('S')) and f is not None:
            append(csv_path(label), f.tolist()+[label, datetime.now().isoformat()], header)
            saved[label]+=1
        if k in (ord('j'), ord('J')): burst=BURST_SAMPLES

        # เปลี่ยน label
        if k in (ord('u'),ord('U')):
            label="UP"; print(">> Label changed to UP")
        if k in (ord('d'),ord('D')):
            label="DOWN"; print(">> Label changed to DOWN")
        if k in (ord('l'),ord('L')):
            label="LEFT"; print(">> Label changed to LEFT")
        if k in (ord('r'),ord('R')):
            label="RIGHT"; print(">> Label changed to RIGHT")
        if k in (ord('n'),ord('N')):
            label="NEUTRAL"; print(">> Label changed to NEUTRAL")

    cap.release(); cv2.destroyAllWindows()

if __name__=="__main__":
    main()
