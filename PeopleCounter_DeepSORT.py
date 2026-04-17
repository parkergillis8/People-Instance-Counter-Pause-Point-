# PeopleCounter_DeepSORT.py — Single-line gate + DeepSORT (mobilenet), no heatmap
import cv2
import numpy as np
import time
import json
import argparse
from pathlib import Path
from collections import deque
import openpyxl

GATE_FILE = "gate.json"

def save_gate(A, B):
    data = {"A": [int(A[0]), int(A[1])], "B": [int(B[0]), int(B[1])]}
    with open(GATE_FILE, "w") as f:
        json.dump(data, f)

def load_gate():
    p = Path(GATE_FILE)
    if not p.exists():
        return None, None
    with open(p, "r") as f:
        data = json.load(f)
    A = tuple(data.get("A", [])) if "A" in data else None
    B = tuple(data.get("B", [])) if "B" in data else None
    return A, B

# ----------------- Detectors -----------------
class HogPeopleDetector:
    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    def __call__(self, frame):
        rects, weights = self.hog.detectMultiScale(frame, winStride=(8,8), padding=(8,8), scale=1.05)
        out=[]
        for (x,y,w,h), s in zip(rects, weights):
            out.append((int(x),int(y),int(x+w),int(y+h), float(s)))
        return out

class YoloPeopleDetector:
    def __init__(self, conf=0.55):
        self.conf = conf
        self.available = False
        try:
            from ultralytics import YOLO  # type: ignore
            self.model = YOLO("yolov8n.pt")
            self.available = True
            print("[INFO] YOLOv8 detector ready.")
        except Exception as e:
            print(f"[WARN] YOLO unavailable ({e}); using HOG.")
    def __call__(self, frame):
        if not self.available:
            return []
        res = self.model.predict(source=frame, verbose=False, conf=self.conf, classes=[0])
        out=[]
        for r in res:
            if getattr(r, "boxes", None) is None:
                continue
            for b in r.boxes:
                x1,y1,x2,y2 = b.xyxy[0].cpu().numpy().tolist()
                conf = float(b.conf[0].item())
                out.append((int(x1),int(y1),int(x2),int(y2),conf))
        return out

def get_detector(prefer_yolo=True, yolo_conf=0.55):
    if prefer_yolo:
        yd = YoloPeopleDetector(conf=yolo_conf)
        if yd.available:
            return yd
    print("[INFO] Using OpenCV HOG person detector.")
    return HogPeopleDetector()

# ----------------- Fallback Hybrid Tracker (simple) -----------------
def _compute_hsv_hist(image, box, bins=(16,16)):
    x1,y1,x2,y2 = map(int, box)
    x1=max(0,x1); y1=max(0,y1)
    x2=min(image.shape[1]-1,x2); y2=min(image.shape[0]-1,y2)
    if x2<=x1 or y2<=y1:
        return np.zeros((bins[0]*bins[1],), dtype=np.float32)
    crop = image[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv],[0,1],None,bins,[0,180,0,256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist.flatten()

def _hist_distance(h1,h2):
    if h1 is None or h2 is None:
        return 1.0
    return float(cv2.compareHist(h1.astype(np.float32).reshape(-1,1),
                                 h2.astype(np.float32).reshape(-1,1),
                                 cv2.HISTCMP_BHATTACHARYYA))

class HybridTracker:
    def __init__(self, max_age_frames=24, iou_thresh=0.35, dist_thresh=80.0, lost_horizon=30):
        self.next_id = 1
        self.tracks = {}
        self.max_age = int(max_age_frames)
        self.iou_thresh = float(iou_thresh)
        self.dist_thresh = float(dist_thresh)
        self.lost = {}
        self.lost_horizon = int(lost_horizon)
    @staticmethod
    def _iou(a,b):
        xA=max(a[0],b[0]); yA=max(a[1],b[1]); xB=min(a[2],b[2]); yB=min(a[3],b[3])
        interW=max(0,xB-xA); interH=max(0,yB-yA); inter=interW*interH
        if inter==0: return 0.0
        areaA=(a[2]-a[0])*(a[3]-a[1]); areaB=(b[2]-b[0])*(b[3]-b[1])
        return inter/float(areaA+areaB-inter+1e-9)
    def _predict(self):
        for tr in self.tracks.values():
            tr["life"] += 1; tr["age"] += 1
            if "vx" in tr and "vy" in tr:
                dx,dy = tr["vx"], tr["vy"]
                tr["x1"]+=int(dx); tr["y1"]+=int(dy)
                tr["x2"]+=int(dx); tr["y2"]+=int(dy)
                tr["cx"]+=int(dx); tr["cy"]+=int(dy)
    def _to_lost(self, tid):
        tr=self.tracks.pop(tid, None)
        if tr is not None:
            tr["frames_since_lost"]=0
            self.lost[tid]=tr
    def _age_lost(self):
        for tid in list(self.lost.keys()):
            self.lost[tid]["frames_since_lost"] += 1
            if self.lost[tid]["frames_since_lost"] > self.lost_horizon:
                del self.lost[tid]
    def update(self, frame, detections):
        self._predict()
        det_boxes=[(x1,y1,x2,y2) for (x1,y1,x2,y2,_) in detections]
        det_centroids=[(int((x1+x2)//2), int((y1+y2)//2)) for (x1,y1,x2,y2) in det_boxes]
        det_hists=[_compute_hsv_hist(frame,b) for b in det_boxes]
        unmatched_dets=set(range(len(detections)))
        unmatched_trks=set(self.tracks.keys())
        matches=[]
        # IoU first
        ious={}
        for tid,tr in self.tracks.items():
            a=(tr["x1"],tr["y1"],tr["x2"],tr["y2"])
            for j,b in enumerate(det_boxes):
                ious[(tid,j)] = self._iou(a,b)
        for (tid,j),ov in sorted(ious.items(), key=lambda kv: kv[1], reverse=True):
            if ov < self.iou_thresh: break
            if tid not in unmatched_trks or j not in unmatched_dets: continue
            matches.append((tid,j)); unmatched_trks.remove(tid); unmatched_dets.remove(j)
        # distance+appearance
        if unmatched_trks and unmatched_dets:
            cand=[]
            for tid in list(unmatched_trks):
                tr=self.tracks[tid]
                for j in list(unmatched_dets):
                    cx,cy = det_centroids[j]
                    dx=cx-tr["cx"]; dy=cy-tr["cy"]
                    d=(dx*dx+dy*dy)**0.5
                    if d<=self.dist_thresh:
                        app_d=_hist_distance(tr.get("hist"), det_hists[j])
                        cost=0.6*(d/self.dist_thresh)+0.4*app_d
                        cand.append(((tid,j),cost))
            for (tid,j),_ in sorted(cand, key=lambda kv: kv[1]):
                if tid not in unmatched_trks or j not in unmatched_dets: continue
                matches.append((tid,j)); unmatched_trks.remove(tid); unmatched_dets.remove(j)
        # update matched
        for tid,j in matches:
            x1,y1,x2,y2,sc = detections[j]
            cx,cy = det_centroids[j]
            tr=self.tracks[tid]
            tr["vx"]=0.7*tr.get("vx",0.0)+0.3*(cx-tr["cx"])
            tr["vy"]=0.7*tr.get("vy",0.0)+0.3*(cy-tr["cy"])
            tr.update({"x1":x1,"y1":y1,"x2":x2,"y2":y2,"cx":cx,"cy":cy,"age":0,"score":sc,"hist":det_hists[j]})
        # new tracks + (simple) lost ignored for brevity
        for j in list(unmatched_dets):
            x1,y1,x2,y2,sc=detections[j]; cx,cy=det_centroids[j]
            tid=self.next_id; self.next_id+=1
            self.tracks[tid]={"x1":x1,"y1":y1,"x2":x2,"y2":y2,"cx":cx,"cy":cy,"age":0,"life":1,
                              "score":sc,"vx":0.0,"vy":0.0,"hist":det_hists[j]}
        # cull stale
        for tid in list(self.tracks.keys()):
            if self.tracks[tid]["age"]>self.max_age:
                self._to_lost(tid)
        self._age_lost()
        out=[]
        for tid,tr in self.tracks.items():
            out.append((tid,tr["x1"],tr["y1"],tr["x2"],tr["y2"],tr["cx"],tr["cy"],tr["life"]))
        return out

# ----------------- DeepSORT wrapper (mobilenet) -----------------
class DeepSortWrapper:
    def __init__(self):
        self.available = False
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort  # type: ignore
            self.ds = DeepSort(
                max_age=30, n_init=2, nn_budget=100, nms_max_overlap=0.7,
                max_cosine_distance=0.2,
                embedder="mobilenet",   # supported out-of-the-box
                half=False              # safer on CPU
            )
            self.available = True
            print("[INFO] DeepSORT tracker ready.")
        except Exception as e:
            print(f"[WARN] DeepSORT unavailable ({e}).")
            self.ds = None
    def update(self, frame, detections):
        if not self.available or self.ds is None:
            return None
        dets=[]
        for (x1,y1,x2,y2,conf) in detections:
            dets.append(([int(x1),int(y1),int(x2-x1),int(y2-y1)], float(conf), "person"))
        tracks=[]
        for t in self.ds.update_tracks(dets, frame=frame):
            if not t.is_confirmed(): 
                continue
            tid=int(t.track_id)
            l, t_, r, b = t.to_ltrb()
            x1,y1,x2,y2 = int(l),int(t_),int(r),int(b)
            cx,cy = int((x1+x2)//2), int((y1+y2)//2)
            life = getattr(t, "age", 1)
            tracks.append((tid,x1,y1,x2,y2,cx,cy,life))
        return tracks

# ----------------- Single-line counter -----------------
class SingleLineCounter:
    def __init__(self, A, B, mode="both", cooldown_sec=0.5):
        self.A = np.array(A, dtype=np.float32)
        self.B = np.array(B, dtype=np.float32)
        v = self.B - self.A
        n = np.array([-v[1], v[0]], dtype=np.float32)
        self.n_hat = n / (np.linalg.norm(n) + 1e-9)
        self.mode = mode
        self.cooldown = float(cooldown_sec)
        self.last_side = {}      # id -> signed distance (side)
        self.last_cross_ts = {}  # id -> last count time
        self.total = 0
        self.dir_counts = {"AtoB": 0, "BtoA": 0}
    def _signed(self, P):
        vAP = np.array(P, dtype=np.float32) - self.A
        return float(np.dot(vAP, self.n_hat))
    def update(self, track_id, cx, cy):
        now = time.time()
        s = self._signed((cx,cy))
        prev = self.last_side.get(track_id, None)
        crossed = False; direction = None
        if prev is not None and s != 0 and prev != 0 and (s*prev) < 0:
            direction = "AtoB" if s > 0 else "BtoA"
            last = self.last_cross_ts.get(track_id, 0.0)
            if (now - last) >= self.cooldown and (self.mode == "both" or self.mode == direction):
                self.total += 1
                self.dir_counts[direction] += 1
                crossed = True
                self.last_cross_ts[track_id] = now
        self.last_side[track_id] = s
        return crossed, direction, self.total

# ----------------- Excel logger -----------------
class XLSXLogger:
    def __init__(self, path):
        if path.lower().endswith(".csv"):
            path = path[:-4] + ".xlsx"
        elif not path.lower().endswith(".xlsx"):
            path = path + ".xlsx"
        self.xlsx_path = path
        self.wb = openpyxl.Workbook()
        self.ws = self.wb.active
        self.ws.title = "Counts"
        self.ws.append(["video_time_sec", "event", "direction", "total", "AtoB", "BtoA"])
    def log(self, tsec, event, direction, total, a2b, b2a):
        self.ws.append([f"{tsec:.3f}", event, direction or "-", total, a2b, b2a])
    def close(self):
        try:
            self.wb.save(self.xlsx_path)
        except Exception as e:
            print(f"[WARN] Could not save Excel: {e}")

# ----------------- UI -----------------
def draw_gate_selector(win_name, frame):
    clone = frame.copy(); pts=[]
    def on_mouse(event,x,y,flags,param):
        nonlocal pts, clone
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x,y))
            cv2.circle(clone,(x,y),4,(0,0,255),-1)
    cv2.setMouseCallback(win_name, on_mouse)
    while True:
        disp = clone.copy()
        cv2.putText(disp, "Click two points for gate, ENTER to finish. 'c' to clear.",
                    (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        if len(pts)==2:
            cv2.line(disp, pts[0], pts[1], (0,255,0), 3)
        cv2.imshow(win_name, disp)
        k = cv2.waitKey(20) & 0xFF
        if k == 13 and len(pts)==2: break
        if k == ord('c'):
            pts=[]; clone=frame.copy()
    cv2.setMouseCallback(win_name, lambda *args: None)
    return pts[0], pts[1]

# ----------------- Main -----------------
def main():
    ap = argparse.ArgumentParser(description="Trail counter (single green line) with DeepSORT tracking (mobilenet).")
    ap.add_argument("--source", default="0", help="Camera index (0) or path/URL to video.")
    ap.add_argument("--headless", action="store_true", help="Run without GUI.")
    ap.add_argument("--csv", default="counts.xlsx", help="Excel output (.xlsx).")
    ap.add_argument("--fps-skip", type=int, default=1, help="Process every Nth frame (1 = all).")

    # Detection
    ap.add_argument("--prefer-yolo", action="store_true")
    ap.add_argument("--yolo-conf", type=float, default=0.55)
    ap.add_argument("--area-min", type=float, default=0.0012)
    ap.add_argument("--roi", default="")

    # Tracking
    ap.add_argument("--max-age", type=int, default=30)
    ap.add_argument("--min-track-life", type=int, default=5)

    # Gate
    ap.add_argument("--mode", choices=["both","AtoB","BtoA"], default="both")
    ap.add_argument("--cooldown", type=float, default=0.5)

    # Recording
    ap.add_argument("--record-out", default="")
    ap.add_argument("--record-raw", default="")
    ap.add_argument("--record-fps", type=float, default=0.0)

    args = ap.parse_args()

    # Timestamped outputs
    ts = time.strftime("%Y%m%d_%H%M%S")
    if args.csv.lower().endswith(".csv"): args.csv = args.csv[:-4] + ".xlsx"
    if args.csv.lower() == "counts.xlsx": args.csv = f"counts_{ts}.xlsx"
    if args.record_out:
        base,dot,ext = args.record_out.rpartition(".")
        args.record_out = f"{base}_{ts}.{ext}" if dot else f"{args.record_out}_{ts}.mp4"
    if args.record_raw:
        base,dot,ext = args.record_raw.rpartition(".")
        args.record_raw = f"{base}_{ts}.{ext}" if dot else f"{args.record_raw}_{ts}.mp4"

    # Open source
    src = args.source
    if src.isdigit(): src = int(src)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    # FPS / writers
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if src_fps <= 1: src_fps = 30.0
    writer_fps = float(args.record_fps) if args.record_fps>0 else float(src_fps)
    writer_fps = max(1.0, writer_fps / max(1, args.fps_skip))

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer_out = cv2.VideoWriter(args.record_out, fourcc, writer_fps, (W,H)) if args.record_out else None
    writer_raw = cv2.VideoWriter(args.record_raw, fourcc, writer_fps, (W,H)) if args.record_raw else None

    detector = get_detector(prefer_yolo=args.prefer_yolo, yolo_conf=args.yolo_conf)
    dsort = DeepSortWrapper()
    hybrid = None if dsort.available else HybridTracker()

    # ROI
    roi_y1, roi_y2 = 0, H
    if args.roi:
        try:
            y1,y2 = args.roi.split(":")
            roi_y1, roi_y2 = int(y1), int(y2)
            roi_y1 = max(0, min(H-1, roi_y1))
            roi_y2 = max(roi_y1+1, min(H, roi_y2))
            print(f"[INFO] Detection ROI y ∈ [{roi_y1}, {roi_y2}]")
        except Exception:
            print("[WARN] Bad --roi; using full frame."); roi_y1, roi_y2 = 0, H

    WIN = "Trail Counter"
    if not args.headless:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    # Gate
    A,B = load_gate()
    ok, frame = cap.read()
    if not ok:
        print("[ERROR] No frames from source."); return

    if (A is None or B is None) and args.headless:
        raise RuntimeError("Headless mode needs a saved gate. Run once without --headless and press 'g' to draw it.")
    if not args.headless and (A is None or B is None):
        tmp = frame.copy()
        cv2.putText(tmp, "Press 'g' to draw SINGLE gate (two clicks). 'q' to quit.",
                    (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
        cv2.imshow(WIN, tmp)

    line_counter = SingleLineCounter(A,B, mode=args.mode, cooldown_sec=args.cooldown) if (A and B) else None

    logger = XLSXLogger(args.csv)
    recent_events = deque(maxlen=5)
    last_count_flash_ts = 0.0

    fps_for_ts = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps_for_ts <= 1: fps_for_ts = writer_fps
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok: break
        if writer_raw is not None: writer_raw.write(frame)

        frame_idx += 1
        if args.fps_skip > 1 and (frame_idx % args.fps_skip != 0): 
            continue

        # keys
        if not args.headless:
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')): break
            if key == ord('g'):
                A,B = draw_gate_selector(WIN, frame)
                save_gate(A,B)
                line_counter = SingleLineCounter(A,B, mode=args.mode, cooldown_sec=args.cooldown)

        # time
        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        t_sec = (t_ms/1000.0) if (t_ms and t_ms>0) else (frame_idx/(fps_for_ts or 30.0))

        # detect
        dets = detector(frame)

        # filter tiny + roi
        area_min = float(args.area_min) * W * H
        filtered=[]
        for (x1,y1,x2,y2,sc) in dets:
            if (x2-x1)*(y2-y1) < area_min: continue
            cy = (y1+y2)//2
            if not (roi_y1 <= cy <= roi_y2): continue
            filtered.append((x1,y1,x2,y2,sc))

        # track
        tracks = dsort.update(frame, filtered) if dsort.available else None
        if tracks is None and hybrid is not None:
            tracks = hybrid.update(frame, filtered)
        if tracks is None:
            tracks = []

        # count
        if line_counter is not None:
            for tid,x1,y1,x2,y2,cx,cy,life in tracks:
                if life < args.min_track_life: 
                    continue
                crossed, direction, total = line_counter.update(tid, cx, cy)
                if crossed:
                    logger.log(t_sec, "crossing", direction, total,
                               line_counter.dir_counts["AtoB"], line_counter.dir_counts["BtoA"])
                    recent_events.append((t_sec, direction, total))
                    last_count_flash_ts = time.time()

        # draw
        vis = frame
        if not args.headless:
            for tid,x1,y1,x2,y2,cx,cy,life in tracks:
                cv2.rectangle(vis,(x1,y1),(x2,y2),(255,255,255),2)
                cv2.putText(vis,f"ID {tid}",(x1,max(0,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)
                cv2.circle(vis,(cx,cy),3,(0,0,0),-1)
                if line_counter is not None and (A and B):
                    vAP = np.array([cx-A[0], cy-A[1]], dtype=np.float32)
                    v = np.array([B[0]-A[0], B[1]-A[1]], dtype=np.float32)
                    n = np.array([-v[1], v[0]], dtype=np.float32)
                    s = float(np.dot(vAP, n/(np.linalg.norm(n)+1e-9)))
                    region = -1 if s < 0 else +1
                    eligible = (life >= args.min_track_life)
                    hud = f"r:{region} life:{life}{' \u2713' if eligible else ''}"
                    cv2.putText(vis, hud, (x1, min(H-4, y2+16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
            if A and B:
                cv2.line(vis, tuple(A), tuple(B), (0,255,0), 3)
                cv2.putText(vis, f"Total: {line_counter.total if line_counter else 0}  "
                                  f"(A->B: {line_counter.dir_counts['AtoB'] if line_counter else 0}  "
                                  f"B->A: {line_counter.dir_counts['BtoA'] if line_counter else 0})",
                            (12,30), cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,0),2)
                cv2.putText(vis, "Keys: g=draw gate, q/ESC=quit",
                            (12,58), cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)
            if (time.time() - last_count_flash_ts) < 0.8:
                cv2.putText(vis, "COUNT!", (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,0,0), 3)
            y0=120
            for i,(ev_t,ev_dir,ev_total) in enumerate(reversed(recent_events)):
                cv2.putText(vis, f"{ev_dir}  total={ev_total}  @ {ev_t:.1f}s",
                            (12, y0+22*i), cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)
            cv2.imshow(WIN, vis)

        if writer_out is not None:
            writer_out.write(vis if not args.headless else frame)

    # cleanup
    cap.release()
    logger.close()
    if writer_out is not None: writer_out.release()
    if writer_raw is not None: writer_raw.release()
    if not args.headless: cv2.destroyAllWindows()

if __name__ == "__main__":
    main()