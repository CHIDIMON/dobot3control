# train.py
import cv2, mediapipe as mp, numpy as np, os, csv
from datetime import datetime
from collections import defaultdict

# ====== CONFIG ======
SAVE_DIR = "dataset"
BURST_SAMPLES = 100
ALLOWED = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in ("J","Z")]  # ปิด J,Z

# ====== FEATURE SCHEMA (ต้องตรงกับ test.py) ======
FING = ["thumb","index","middle","ring","pinky"]
TIP  = [4,8,12,16,20]
TIP_MCP = [("thumb",(4,1)),("index",(8,5)),("middle",(12,9)),("ring",(16,13)),("pinky",(20,17))]
FEAT=[]; [FEAT.append(f"dist_wrist_{f}_tip") for f in FING]                                 # ระยะ wrist→tip (5)
[[FEAT.append(f"ang_{n}_{p}") for p in["mcp_pip_dip","pip_dip_tip"]] for n in FING[1:]]     # มุมข้อ 2 จุด/นิ้ว (8)
[FEAT.extend([f"{f}_tip_dx",f"{f}_tip_dy",f"{f}_tip_dz"]) for f in FING]                     # เวกเตอร์ tip เทียบ wrist (15)
[[FEAT.append(f"dot_{FING[i]}_{FING[j]}") for j in range(i+1,len(FING))] for i in range(len(FING))]  # dot คู่เวกเตอร์นิ้ว (10)
FEAT+=["palm_nx","palm_ny","palm_nz"]+[f"dot_n_{n}" for n,_ in TIP_MCP]+["mirror_flag"]     # ปกติมือ + dot กับ normal + ธง mirror (9)

# ====== IO helper ======
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def csv_path(lbl): return os.path.join(SAVE_DIR, f"{lbl}.csv")
def append(csvfp, row, header=None):
    """บันทึก 1 แถวลง CSV (เขียน header ให้ครั้งแรกของไฟล์)"""
    new = not os.path.isfile(csvfp)
    with open(csvfp, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new and header: w.writerow(header)
        w.writerow(row)

# ====== Feature extractor (คำนวณเองจาก (x,y,z) 21 จุด) ======
def feats(lms):
    p = np.array(lms, float); eps = 1e-9
    # normalize: translate ให้วงรอบที่ wrist, scale ตามระยะ wrist→middle_mcp (index=0,9)
    s = np.linalg.norm(p[9] - p[0]); s = s if s > eps else eps
    p = (p - p[0]) / s; w = p[0]
    # mirror-invariant: ถ้า thumb อยู่ซ้าย pinky ให้สะท้อนแกน x
    mir = 1.0 if p[4,0] < p[20,0] else 0.0
    if mir: p[:,0] *= -1

    out = []
    # 1) ระยะ wrist→tip
    out += [float(np.linalg.norm(p[i]-w)) for i in TIP]

    # 2) มุมข้อ (MCP–PIP–DIP, PIP–DIP–TIP) สำหรับ index/middle/ring/pinky
    J = [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]
    def ang(a,b):
        a = a / (np.linalg.norm(a) + eps)
        b = b / (np.linalg.norm(b) + eps)
        return float(np.degrees(np.arccos(np.clip(np.dot(a,b), -1, 1))))
    for mcp,pip,dip,tip in J:
        v1,v2,v3 = p[pip]-p[mcp], p[dip]-p[pip], p[tip]-p[dip]
        out += [ang(v1,v2), ang(v2,v3)]

    # 3) เวกเตอร์ tip เทียบ wrist (dx,dy,dz)
    for i in TIP: out += list(p[i] - w)

    # 4) dot จับคู่ MCP→TIP ของนิ้ว
    vec = [p[t] - p[m] for _,(t,m) in TIP_MCP]
    for i in range(len(vec)):
        for j in range(i+1, len(vec)):
            out.append(float(np.dot(vec[i], vec[j])))

    # 5) palm normal (unit) + 6) dot(normal, MCP→TIP)
    n = np.cross(p[5]-p[0], p[17]-p[0]); n /= (np.linalg.norm(n) + eps)
    out += list(n) + [float(np.dot(n, v/(np.linalg.norm(v)+eps))) for v in vec]

    # 7) mirror flag
    out.append(mir)

    x = np.asarray(out, np.float32)
    return None if (np.any(~np.isfinite(x)) or len(x)!=len(FEAT)) else x

def main():
    ensure_dir(SAVE_DIR)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("Cannot open camera")
    hands = mp.solutions.hands.Hands(max_num_hands=1, model_complexity=1)
    draw  = mp.solutions.drawing_utils

    label = "A"
    saved = defaultdict(int)
    burst = 0
    header = FEAT + ["label", "t"]

    while True:
        ok, frm = cap.read()
        if not ok: continue
        frm = cv2.flip(frm, 1)
        res = hands.process(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))

        f = None
        if res.multi_hand_landmarks:
            hnd = res.multi_hand_landmarks[0]
            draw.draw_landmarks(frm, hnd, mp.solutions.hands.HAND_CONNECTIONS)
            f = feats([(lm.x,lm.y,lm.z) for lm in hnd.landmark])

        # ===== บันทึกแบบ Burst (ถ้าเปิดอยู่และมีฟีเจอร์) =====
        if burst > 0 and f is not None:
            append(csv_path(label), f.tolist() + [label, datetime.now().isoformat()], header)
            saved[label] += 1; burst -= 1

        # ===== HUD (แถบสถานะด้านบน) =====
        H,W = frm.shape[:2]
        cv2.rectangle(frm,(0,0),(W,100),(0,0,0),-1)
        cv2.putText(frm,f"Label: {label} (A-Z; no J,Z)  |  S=save  J=burst({BURST_SAMPLES})  ESC/z=quit",
                    (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
        cv2.putText(frm,f"Saved: {dict(saved)}   Burst left: {burst}",
                    (10,82), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,255), 1)
        cv2.imshow("ASL Data Collector", frm)

        # ===== คีย์บอร์ดคอนโทรล =====
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord('z')):  # ESC / q ออก
            break
        # เปลี่ยน label: รองรับทั้ง a-z และ A-Z (บังคับเป็นตัวใหญ่)
        if (ord('a')<=k<=ord('z')) or (ord('A')<=k<=ord('Z')):
            cand = chr(k).upper()
            if cand in ALLOWED: label = cand
        # บันทึก 1 ตัวอย่าง
        if k in (ord('s'), ord('S')) and f is not None:
            append(csv_path(label), f.tolist() + [label, datetime.now().isoformat()], header)
            saved[label] += 1
        # เริ่ม Burst ด้วย J/j ตามที่ขอ
        if k in (ord('j'), ord('J')):
            burst = BURST_SAMPLES

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
