#!/usr/bin/env python3
"""
People tracking + lingering heatmap with QuickTime-friendly H.264 output.

Outputs (in --outdir):
  - heatmap_overlay.mp4   (H.264 avc1, QT-friendly, or mp4v fallback)
  - heatmap.png           (static overlay on last frame)
  - dwell_grid.csv        (grid cell dwell seconds)
  - linger_events.csv     (per-track linger segments)
"""

import argparse, os, math, csv, sys
from collections import deque, defaultdict
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import supervision as sv


# --------------------------
# Speed estimator (rolling window)
# --------------------------
class SpeedEstimator:
    def __init__(self, window_frames=15):
        self.window = window_frames
        self.history = defaultdict(lambda: deque(maxlen=self.window))

    def update_and_speed(self, track_id, cx, cy, fps):
        q = self.history[track_id]
        q.append((cx, cy))
        if len(q) < 2 or fps <= 0:
            return 0.0
        (ox, oy) = q[0]
        (nx, ny) = q[-1]
        dist_px = math.hypot(nx - ox, ny - oy)
        seconds = (len(q) - 1) / fps
        return dist_px / seconds if seconds > 0 else 0.0


# --------------------------
# Dwell heatmap accumulator (grid)
# --------------------------
class DwellGrid:
    def __init__(self, width, height, cols, rows):
        self.W, self.H = width, height
        self.cols, self.rows = cols, rows
        self.cell_w = width / cols
        self.cell_h = height / rows
        self.grid = np.zeros((rows, cols), dtype=np.float32)

    def add_point(self, cx, cy, seconds):
        col = int(np.clip(cx / self.cell_w, 0, self.cols - 1))
        row = int(np.clip(cy / self.cell_h, 0, self.rows - 1))
        self.grid[row, col] += seconds

    def to_dataframe(self):
        data = [{"row": r, "col": c, "dwell_seconds": float(self.grid[r, c])}
                for r in range(self.rows) for c in range(self.cols)]
        return pd.DataFrame(data)

    def to_heatmap_overlay(self, base_bgr, alpha=0.55):
        g = self.grid.copy()
        m = g.max()
        norm = (g / m) if m > 0 else g
        hm = cv2.resize(norm, (self.W, self.H), interpolation=cv2.INTER_CUBIC)
        hm_u8 = (hm * 255).astype(np.uint8)
        color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(color, alpha, base_bgr, 1 - alpha, 0)
        return overlay


def make_writer(out_path, fps, size, preferred_codec="avc1"):
    """Try QuickTime-friendly avc1 first, fall back to mp4v if needed."""
    W, H = size
    def _open(fourcc_str):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
        return writer

    # Try avc1
    writer = _open(preferred_codec)
    if writer.isOpened():
        return writer, preferred_codec

    # Fallback to mp4v
    writer = _open("mp4v")
    if writer.isOpened():
        return writer, "mp4v"

    raise RuntimeError("Failed to open VideoWriter with 'avc1' and 'mp4v'. "
                       "Try a different output directory or check codec support.")


def parse_args():
    ap = argparse.ArgumentParser(description="People Tracking Lingering Heatmap (QuickTime-friendly)")
    ap.add_argument("--video", required=True, help="Path to input video")
    ap.add_argument("--model", default="yolov8m.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--grid", nargs=2, type=int, default=[48, 27], metavar=("COLS","ROWS"))
    ap.add_argument("--linger_speed_px_s", type=float, default=40.0, help="Below this px/s = lingering")
    ap.add_argument("--linger_window", type=int, default=15, help="Frames for speed window")
    ap.add_argument("--alpha", type=float, default=0.55, help="Overlay alpha")
    ap.add_argument("--fps_out", type=int, default=30)
    ap.add_argument("--device", default=None, help="mps|cpu|cuda (ultralytics device)")
    ap.add_argument("--save_every_n", type=int, default=0, help="Optional: save sampled frames (0=off)")
    ap.add_argument("--max_frames", type=int, default=0, help="Process only first N frames (0=all)")
    ap.add_argument("--outdir", default="outputs")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or args.fps_out
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) else -1
    print(f"[info] Video: {W}x{H} @ {fps_in:.2f} fps, frames: {total_frames}")

    # Model + device
    model = YOLO(args.model)
    if args.device:
        try:
            model.to(args.device)
        except Exception as e:
            print(f"[warn] Could not move model to device '{args.device}': {e}")
    byte_tracker = sv.ByteTrack()

    # Accumulators
    dwell = DwellGrid(W, H, args.grid[0], args.grid[1])
    speed_est = SpeedEstimator(window_frames=args.linger_window)

    # Writer (QT-friendly)
    out_path = os.path.join(args.outdir, "heatmap_overlay.mp4")
    writer, codec_used = make_writer(out_path, args.fps_out, (W, H), preferred_codec="avc1")
    print(f"[info] VideoWriter opened with codec: {codec_used} -> {out_path}")

    # Sanity check
    if not writer.isOpened():
        raise RuntimeError("VideoWriter failed to open (codec/permissions).")

    # Linger event logging
    active_linger = {}   # tid -> dict(start_f,start_t,cx,cy)
    linger_rows = []

    # Loop
    person_id = 0
    frame_idx = 0
    save_count = 0
    last_frame_bgr = None

    # Progress cadence
    PROG_STEP = max(1, int((fps_in or 30) * 2))  # print ~ every 2 sec

    # If user wants a quick test
    hard_stop = args.max_frames if args.max_frames > 0 else float("inf")

    try:
        while frame_idx < hard_stop:
            ret, frame = cap.read()
            if not ret:
                break
            last_frame_bgr = frame.copy()
            t_sec = frame_idx / (fps_in or args.fps_out)

            # Inference (verbose off to reduce spam; we print ourselves)
            results = model.predict(
                source=frame,
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False,
                device=args.device if args.device else None
            )[0]

            # Convert to supervision.Detections (people only)
            if results.boxes is None or results.boxes.shape[0] == 0:
                detections = sv.Detections.empty()
            else:
                xyxy = results.boxes.xyxy.cpu().numpy()
                cls  = results.boxes.cls.cpu().numpy().astype(int)
                conf = results.boxes.conf.cpu().numpy()
                mask = (cls == person_id)
                xyxy, conf = xyxy[mask], conf[mask]
                detections = sv.Detections(xyxy=xyxy, confidence=conf)

            # Track
            tracked = byte_tracker.update_with_detections(detections=detections)

            # Dwell accumulation (if lingering)
            for i in range(len(tracked)):
                x1, y1, x2, y2 = tracked.xyxy[i]
                tid = int(tracked.tracker_id[i])
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)

                speed = speed_est.update_and_speed(tid, cx, cy, fps=fps_in)
                if speed <= args.linger_speed_px_s:
                    dwell.add_point(cx, cy, 1.0 / (fps_in or args.fps_out))
                    if tid not in active_linger:
                        active_linger[tid] = {"start_f": frame_idx, "start_t": t_sec, "cx": cx, "cy": cy}
                else:
                    if tid in active_linger:
                        seg = active_linger.pop(tid)
                        dur = t_sec - seg["start_t"]
                        linger_rows.append({
                            "track_id": tid,
                            "start_time_s": seg["start_t"],
                            "end_time_s": t_sec,
                            "duration_s": max(dur, 0.0),
                            "start_frame": seg["start_f"],
                            "end_frame": frame_idx,
                            "cx": seg["cx"], "cy": seg["cy"]
                        })

            # Close segments for disappeared IDs
            current_ids = set(int(t) for t in (tracked.tracker_id if len(tracked) else []))
            for tid in list(active_linger.keys()):
                if tid not in current_ids:
                    seg = active_linger.pop(tid)
                    dur = t_sec - seg["start_t"]
                    linger_rows.append({
                        "track_id": tid,
                        "start_time_s": seg["start_t"],
                        "end_time_s": t_sec,
                        "duration_s": max(dur, 0.0),
                        "start_frame": seg["start_f"],
                        "end_frame": frame_idx,
                        "cx": seg["cx"], "cy": seg["cy"]
                    })

            # Render & write overlay frame
            overlay = dwell.to_heatmap_overlay(frame, alpha=args.alpha)
            writer.write(overlay)

            # Optional sampling
            if args.save_every_n > 0 and (frame_idx % args.save_every_n == 0):
                cv2.imwrite(os.path.join(args.outdir, f"sample_{save_count:05d}.jpg"), overlay)
                save_count += 1

            # Progress
            if frame_idx % PROG_STEP == 0:
                print(f"[progress] frame {frame_idx:,}  (~{t_sec:,.1f}s)  tracks={len(tracked)}")

            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    # Close any open linger segments at EOF
    final_t = frame_idx / (fps_in or args.fps_out)
    for tid, seg in active_linger.items():
        dur = final_t - seg["start_t"]
        linger_rows.append({
            "track_id": tid,
            "start_time_s": seg["start_t"],
            "end_time_s": final_t,
            "duration_s": max(dur, 0.0),
            "start_frame": seg["start_f"],
            "end_frame": frame_idx,
            "cx": seg["cx"], "cy": seg["cy"]
        })
    active_linger.clear()

    # Exports
    dwell_df = dwell.to_dataframe()
    dwell_csv = os.path.join(args.outdir, "dwell_grid.csv")
    dwell_df.to_csv(dwell_csv, index=False)

    linger_csv = os.path.join(args.outdir, "linger_events.csv")
    with open(linger_csv, "w", newline="") as f:
        writer_csv = csv.DictWriter(f, fieldnames=[
            "track_id","start_time_s","end_time_s","duration_s",
            "start_frame","end_frame","cx","cy"
        ])
        writer_csv.writeheader()
        writer_csv.writerows(linger_rows)

    if last_frame_bgr is not None:
        png = dwell.to_heatmap_overlay(last_frame_bgr, alpha=args.alpha)
        cv2.imwrite(os.path.join(args.outdir, "heatmap.png"), png)

    print("[OK] Wrote:")
    print(f"  {os.path.join(args.outdir, 'heatmap_overlay.mp4')}")
    print(f"  {os.path.join(args.outdir, 'heatmap.png')}")
    print(f"  {dwell_csv}")
    print(f"  {linger_csv}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[interrupt] Exiting early.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(2)