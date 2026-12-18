"""E12 (v2, opcional): latência do YOLO26n em CPU via ONNX e concordância com o RF-DETR-N.

Roda SÓ no ambiente separado deste diretório (Ultralytics é AGPL-3.0):

    cd third_party_baselines/ultralytics
    uv sync
    uv run python bench_yolo26n.py --frames ../../data/e12/frames \
        --out ../../eval/results/e12_yolo.json --compare ../../data/e12/rfdetr_detections.json

``--frames``: diretório com os 256 JPGs do golden (exportados pelo ambiente principal).
``--compare``: JSON ``{"<arquivo>.jpg": [[x1, y1, x2, y2, "classe", conf], ...]}`` com as
detecções do RF-DETR-N nos mesmos frames; conta detecções concordantes (mesma classe, IoU ≥ 0,5).
Este script não importa ``ctrlf`` e ``ctrlf`` não importa este script.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

IOU_MATCH = 0.5


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def agreement(ours: list[list], theirs: list[list]) -> int:  # type: ignore[type-arg]
    """Pareamento guloso 1-para-1: mesma classe e IoU ≥ 0,5."""
    used: set[int] = set()
    matched = 0
    for a in ours:
        for j, b in enumerate(theirs):
            if j not in used and a[4] == b[4] and box_iou(a[:4], b[:4]) >= IOU_MATCH:
                used.add(j)
                matched += 1
                break
    return matched


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100.0
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--weights", default="yolo26n.pt", help="baixado pela Ultralytics [NV]")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--compare", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("e12_yolo.json"))
    args = ap.parse_args()
    frames = sorted(args.frames.glob("*.jpg"))
    if not frames:
        print(f"sem frames em {args.frames} (PENDENTE usuário)", file=sys.stderr)
        return 2
    from ultralytics import YOLO

    onnx_path = YOLO(args.weights).export(format="onnx")  # CPU ONNX, como o RF-DETR-N
    model = YOLO(onnx_path)
    model.predict(str(frames[0]), conf=args.conf, verbose=False)  # aquecimento
    latencies, detections = [], {}
    for frame in frames:
        t0 = time.perf_counter()
        result = model.predict(str(frame), conf=args.conf, verbose=False)[0]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        names = result.names
        detections[frame.name] = [
            [*map(float, box.xyxy[0].tolist()), names[int(box.cls)], float(box.conf)]
            for box in result.boxes
        ]
    report = {
        "n_frames": len(frames),
        "latency_p50_ms": round(statistics.median(latencies), 2),
        "latency_p95_ms": round(percentile(latencies, 95), 2),
        "n_detections": sum(len(v) for v in detections.values()),
    }
    if args.compare:
        theirs = json.loads(args.compare.read_text(encoding="utf-8"))
        report["n_agree_iou50"] = sum(
            agreement(detections[k], theirs.get(k, [])) for k in detections
        )
        report["n_detections_rfdetr"] = sum(len(v) for v in theirs.values())
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
