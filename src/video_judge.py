"""영상 한 개를 읽어 사고 여부를 판정하고, 결과 영상과 판정 기록을 저장한다.

판정 방식
- 5프레임마다 한 번 모델로 검사한다(30fps 영상이면 1초에 6번).
- 최근 10번의 검사 중 6번 이상 '사고' 박스가 나오면 ACCIDENT DETECTED로 판정한다.
  한두 번의 순간 오탐으로 판정이 흔들리지 않게 하기 위함이다.
- 신뢰도 0.6 이상 박스만 쓴다.
- 추론 전에 프레임을 학습 해상도에 맞춰 레터박스(비율 유지 + 회색 여백)로 바꾸고,
  찾은 박스 좌표는 원본 프레임 좌표로 되돌려 그린다.

사고 클래스 확인
- 클래스 이름을 부분 문자열로 비교하면 'non-accident'에도 'accident'가 들어 있어 비사고 박스까지
  사고로 셀 수 있다. 그래서 이름이 정확히 'accident'인 클래스 번호를 찾아 번호로 비교한다.

사용법:
    python src/video_judge.py --weights weights/v1_best.pt --video sample.mp4 --out outputs
"""
import argparse
import csv
import os
import shutil
import subprocess
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

FRAME_SKIP = 5      # 5프레임마다 1번 검사
BUFFER_SIZE = 10    # 최근 검사 결과 10개를 기억
THRESHOLD = 6       # 10번 중 6번 이상 사고면 사고로 판정
CONF = 0.6          # 박스 신뢰도 기준
ACCIDENT_CLASS_NAME = "accident"


def find_accident_class_id(names):
    """모델 클래스 중 이름이 정확히 'accident'인 번호를 찾는다."""
    for class_id, name in names.items():
        if name.strip().lower() == ACCIDENT_CLASS_NAME:
            return int(class_id)
    raise ValueError(f"모델에 '{ACCIDENT_CLASS_NAME}' 클래스가 없습니다: {names}")


def letterbox(frame, target_size):
    """긴 변을 target_size에 맞추고, 남는 부분은 회색(114) 여백으로 채운 정사각형을 만든다."""
    h, w = frame.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA  # 저해상도는 확대, 고해상도는 축소
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, scale, top, left


def to_original_coords(box_xyxy, scale, top, left, width, height):
    """레터박스 좌표를 원본 프레임 좌표로 되돌리고, 프레임 밖으로 나가지 않게 자른다."""
    x1, y1, x2, y2 = box_xyxy
    x1, x2 = (x1 - left) / scale, (x2 - left) / scale
    y1, y2 = (y1 - top) / scale, (y2 - top) / scale
    x1, x2 = max(0, int(x1)), min(width, int(x2))
    y1, y2 = max(0, int(y1)), min(height, int(y2))
    return x1, y1, x2, y2


def draw(frame, boxes, status, buffer_count):
    """사고 박스와 판정 상태를 프레임 위에 그린다."""
    for (x1, y1, x2, y2, conf) in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(frame, f"accident {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    color = (0, 0, 255) if status != "NORMAL" else (0, 255, 0)
    cv2.putText(frame, f"STATUS: {status}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    cv2.putText(frame, f"Buffer: {buffer_count}/{BUFFER_SIZE}", (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def judge_video(weights, video, out_dir, imgsz=1280, use_letterbox=True):
    model = YOLO(weights)
    accident_id = find_accident_class_id(model.names)

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f"영상을 열 수 없습니다: {video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"입력 영상: {width}x{height}, {fps:.1f}fps")

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video))[0]
    raw_path = os.path.join(out_dir, f"{stem}_raw.mp4")
    final_path = os.path.join(out_dir, f"{stem}_judged.mp4")
    log_path = os.path.join(out_dir, f"{stem}_timeline.csv")

    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    state_buffer = deque(maxlen=BUFFER_SIZE)
    status, last_boxes, frame_count = "NORMAL", [], 0

    with open(log_path, "w", newline="", encoding="utf-8") as log_file:
        log = csv.writer(log_file)
        log.writerow(["frame", "seconds", "accident_box", "buffer_count", "status"])

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_count += 1

            if frame_count % FRAME_SKIP == 0:
                if use_letterbox:
                    inp, scale, top, left = letterbox(frame, imgsz)
                else:
                    inp, scale, top, left = frame, 1.0, 0, 0
                result = model.predict(inp, conf=CONF, imgsz=imgsz, verbose=False)[0]

                boxes = []
                for box in result.boxes:
                    if int(box.cls) != accident_id:  # 사고 클래스만 사용 (번호로 비교)
                        continue
                    coords = to_original_coords(box.xyxy[0].tolist(), scale, top, left, width, height)
                    boxes.append((*coords, float(box.conf)))

                state_buffer.append(bool(boxes))
                last_boxes = boxes
                status = "ACCIDENT DETECTED!" if state_buffer.count(True) >= THRESHOLD else "NORMAL"
                log.writerow([frame_count, round(frame_count / fps, 2), int(bool(boxes)),
                              state_buffer.count(True), status])

            draw(frame, last_boxes, status, state_buffer.count(True))
            writer.write(frame)

    cap.release()
    writer.release()

    # 브라우저에서 재생되도록 H.264로 다시 저장 (ffmpeg가 있을 때)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-i", raw_path, "-vcodec", "libx264", final_path],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if os.path.exists(final_path):
            os.remove(raw_path)
    else:
        final_path = raw_path

    print(f"결과 영상: {final_path}")
    print(f"판정 기록: {log_path}")
    return final_path, log_path


def main():
    parser = argparse.ArgumentParser(description="영상 사고 판정")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--imgsz", type=int, default=1280, help="학습 해상도와 같게")
    parser.add_argument("--no-letterbox", action="store_true", help="레터박스 없이 원본 프레임으로 추론")
    args = parser.parse_args()
    judge_video(args.weights, args.video, args.out, args.imgsz, not args.no_letterbox)


if __name__ == "__main__":
    main()
