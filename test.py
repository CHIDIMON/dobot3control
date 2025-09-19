# test.py — เปิดกล้องทันที, ยืนยัน 3 วิ, ออกด้วย q/ESC + ครอปกล้องกำหนดเอง
import os, glob, time, cv2, mediapipe as mp, numpy as np, pandas as pd
from collections import Counter
from sklearn.ensemble import RandomForestClassifier

# ===== CONFIG =====
SAVE_DIR="dataset"          # โฟลเดอร์ CSV จาก train.py
STABLE_MS=700              # เวลาคงสัญญาณเพื่อ CONFIRMED

# ==== CROP CONFIG (เลือก 1 โหมด) ====
CROP_MODE="REL"             # "REL" = สัดส่วน (0..1), "ABS" = พิกเซล
# โหมด REL: ตัดขอบซ้าย/ขวา/บน/ล่างเป็น "สัดส่วน" ของภาพ (0=ไม่ตัด, 0.1=ตัด 10%)
CROP_REL=dict(left=0.6, right=0.00, top=0.00, bottom=0.00)
# โหมด ABS: ตัดขอบด้วย "พิกเซล" (เช่น ซ้าย 200 พิกเซล)
CROP_ABS=dict(left_px=0, right_px=0, top_px=0, bottom_px=0)

# ===== FEATURE SCHEMA (ต้องตรงกับ train.py) =====
FINGERS=["thumb","index","middle","ring","pinky"]
TIP_IDS=[4,8,12,16,20]
TIP_MCP=[("thumb",(4,1)),("index",(8,5)),("middle",(12,9)),("ring",(16,13)),("pinky",(20,17))]
FEAT=[]; [FEAT.append(f"dist_wrist_{f}_tip") for f in FINGERS]
[[FEAT.append(f"ang_{n}_{p}") for p in["mcp_pip_dip","pip_dip_tip"]] for n in FINGERS[1:]]
[FEAT.extend([f"{f}_tip_dx",f"{f}_tip_dy",f"{f}_tip_dz"]) for f in FINGERS]
[[FEAT.append(f"dot_{FINGERS[i]}_{FINGERS[j]}") for j in range(i+1,len(FINGERS))] for i in range(len(FINGERS))]
FEAT+=["palm_nx","palm_ny","palm_nz"]+[f"dot_n_{n}" for n,_ in TIP_MCP]+["mirror_flag"]

# ===== Utils: crop ภาพตามแกน =====
def apply_crop(img):
    """คืนภาพที่ครอปแล้วตาม CROP_MODE (REL/ABS). ถ้ากรอบไม่ถูกต้องจะคืนภาพเดิม"""
    h, w = img.shape[:2]
    if CROP_MODE.upper()=="REL":
        L=int(w*CROP_REL.get("left",0)); R=int(w*CROP_REL.get("right",0))
        T=int(h*CROP_REL.get("top",0));  B=int(h*CROP_REL.get("bottom",0))
    else:  # ABS (พิกเซล)
        L=int(CROP_ABS.get("left_px",0)); R=int(CROP_ABS.get("right_px",0))
        T=int(CROP_ABS.get("top_px",0));  B=int(CROP_ABS.get("bottom_px",0))

    x1=max(0, L); y1=max(0, T)
    x2=min(w, w-R); y2=min(h, h-B)
    if x2-x1<=0 or y2-y1<=0:  # ครอปผิดพลาด → คืนภาพเดิม
        return img
    return img[y1:y2, x1:x2]

# ===== Landmark → Feature vector =====
def feats(lms):
    p=np.array(lms,float); p=(p-p[0])/np.linalg.norm(p[9]-p[0])+1e-9; w=p[0]  # normalize (ย่อ+อิงข้อมือ)
    if p[4,0]<p[20,0]: p[:,0]*=-1; m=1  # mirror-invariant + ธง
    else: m=0
    f=[np.linalg.norm(p[i]-w) for i in TIP_IDS]                              # 1) dist wrist->tip
    for ids in [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]:         # 2) มุมข้อนิ้ว 2 มุม/นิ้ว
        v=[p[ids[1]]-p[ids[0]],p[ids[2]]-p[ids[1]],p[ids[3]]-p[ids[2]]]
        ang=lambda a,b: np.degrees(np.arccos(np.clip(np.dot(a/np.linalg.norm(a),b/np.linalg.norm(b)),-1,1)))
        f+=[ang(v[0],v[1]),ang(v[1],v[2])]
    for i in TIP_IDS: f+=list(p[i]-w)                                        # 3) tip diffs (dx,dy,dz)
    vec=[p[t]-p[m] for _,(t,m) in TIP_MCP]                                   # 4) dot คู่ MCP->TIP
    for i in range(len(vec)): [f.append(np.dot(vec[i],vec[j])) for j in range(i+1,len(vec))]
    n=np.cross(p[5]-p[0],p[17]-p[0]); n/=np.linalg.norm(n)+1e-9; f+=list(n)  # 5) palm normal
    f+=[np.dot(n,v/np.linalg.norm(v)) for v in vec]+[m]                      # 6) dot(n, vector) + 7) mirror flag
    return np.array(f,np.float32)

# ===== Load dataset + train (เร็ว ๆ) =====
def load():
    dfs=[pd.read_csv(fp)[FEAT+["label"]] for fp in glob.glob(os.path.join(SAVE_DIR,"*.csv"))]
    data=pd.concat(dfs); return data[FEAT].values.astype(np.float32),data["label"].str.upper().values

X,y=load(); print("[INFO]",Counter(y))
clf=RandomForestClassifier(n_estimators=200, random_state=42).fit(X,y)

# ===== Live camera =====
hands=mp.solutions.hands.Hands(max_num_hands=1)
cap=cv2.VideoCapture(0)
last=None; t0=0; conf=None

while True:
    ok,frm=cap.read()
    if not ok: continue
    frm=cv2.flip(frm,1)

    # ---- ครอปตามที่ตั้งค่า ----
    frm=apply_crop(frm)

    # ประมวลผล landmark + ทำนาย
    res=hands.process(cv2.cvtColor(frm,cv2.COLOR_BGR2RGB))
    msg,color="No hand",(0,0,255)
    if res.multi_hand_landmarks:
        lms=[(lm.x,lm.y,lm.z) for lm in res.multi_hand_landmarks[0].landmark]
        f=feats(lms); pred=clf.predict([f])[0]
        if pred!=last: last,t0,conf=pred,time.time(),None
        elif time.time()-t0>=STABLE_MS/1000: conf=pred
        msg = f"CONFIRMED:{conf}" if conf else f"Pending:{last}"
        color = (0,255,0) if conf else (0,255,255)
        mp.solutions.drawing_utils.draw_landmarks(
            frm, res.multi_hand_landmarks[0], mp.solutions.hands.HAND_CONNECTIONS
        )

    # HUD
    cv2.rectangle(frm,(0,0),(frm.shape[1],60),(0,0,0),-1)
    cv2.putText(frm,msg,(10,40),cv2.FONT_HERSHEY_SIMPLEX,1,color,2)
    cv2.imshow("ASL Live (Crop)",frm)

    # ออกด้วย ESC / q / Q
    key=cv2.waitKey(1)&0xFF
    if key in (27, ord('q'), ord('Q')): break

cap.release(); cv2.destroyAllWindows()
