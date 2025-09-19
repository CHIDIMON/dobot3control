import os, glob, time, cv2, mediapipe as mp, numpy as np, pandas as pd
from collections import Counter
from sklearn.ensemble import RandomForestClassifier

SAVE_DIR="face_dataset"
STABLE_MS=700

KEY_IDX = {"nose":1,"left_eye":33,"right_eye":263,"mouth":13,"chin":152}
FEAT = ["dx_left_eye","dy_left_eye","dx_right_eye","dy_right_eye",
        "dx_mouth","dy_mouth","dx_chin","dy_chin","mouth_open","eye_dist"]

def feats(lms):
    pts=np.array([(lm.x,lm.y) for lm in lms])
    nose=pts[KEY_IDX["nose"]]
    scale=np.linalg.norm(pts[KEY_IDX["left_eye"]]-pts[KEY_IDX["right_eye"]])+1e-9
    ptsn=(pts-nose)/scale
    le=ptsn[KEY_IDX["left_eye"]]; re=ptsn[KEY_IDX["right_eye"]]
    mo=ptsn[KEY_IDX["mouth"]]; ch=ptsn[KEY_IDX["chin"]]
    mouth_open=np.linalg.norm(mo-nose); eye_dist=np.linalg.norm(le-re)
    return np.array([*le,*re,*mo,*ch,mouth_open,eye_dist],np.float32)

def load():
    dfs=[pd.read_csv(fp)[FEAT+["label"]] for fp in glob.glob(os.path.join(SAVE_DIR,"*.csv"))]
    data=pd.concat(dfs); return data[FEAT].values.astype(np.float32), data["label"].values

X,y=load(); print("[INFO]",Counter(y))
clf=RandomForestClassifier(n_estimators=200,random_state=42).fit(X,y)

face=mp.solutions.face_mesh.FaceMesh(max_num_faces=1)
cap=cv2.VideoCapture(0)
last=None; t0=0; conf=None

while True:
    ok,frm=cap.read()
    if not ok: continue
    frm=cv2.flip(frm,1)
    rgb=cv2.cvtColor(frm,cv2.COLOR_BGR2RGB)
    res=face.process(rgb)

    msg,color="No face",(0,0,255)
    if res.multi_face_landmarks:
        lms=res.multi_face_landmarks[0].landmark
        f=feats(lms); pred=clf.predict([f])[0]
        if pred!=last: last,t0,conf=pred,time.time(),None
        elif time.time()-t0>=STABLE_MS/1000: conf=pred
        msg=f"CONFIRMED:{conf}" if conf else f"Pending:{last}"
        color=(0,255,0) if conf else (0,255,255)
        mp.solutions.drawing_utils.draw_landmarks(frm,res.multi_face_landmarks[0],
                                                  mp.solutions.face_mesh.FACEMESH_TESSELATION)

    cv2.rectangle(frm,(0,0),(frm.shape[1],60),(0,0,0),-1)
    cv2.putText(frm,msg,(10,40),cv2.FONT_HERSHEY_SIMPLEX,1,color,2)
    cv2.imshow("Face Live",frm)

    k=cv2.waitKey(1)&0xFF
    if k in (27,ord('q'),ord('Q')): break

cap.release(); cv2.destroyAllWindows()
