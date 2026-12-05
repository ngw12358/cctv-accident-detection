"""검증 · test 데이터로 이미지 단위 성능을 잰다 (Ultralytics 검증 기능).

- Precision: 사고로 판정한 것 중 실제 사고의 비율
- Recall: 실제 사고 중 찾아낸 비율
- mAP50 / mAP50-95: 박스 겹침 50% 기준 / 50 ~ 95% 기준 평균 정밀도
- 클래스별 mAP50: 사고 · 비사고 중 약한 클래스 확인

사용법:
    python src/evaluate.py --weights weights/v1_best.pt --data datasets/ds1/data.yaml --imgsz 1280
    python src/evaluate.py --weights weights/v2_best.pt --data datasets/combined/data.yaml --split test
"""
import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="검증 · test 데이터 평가")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--split", default="val", choices=["val", "test"], help="평가할 분할 (README 결과는 test)")
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=args.imgsz, split=args.split)

    print(f"Precision : {metrics.box.mp:.3f}")
    print(f"Recall    : {metrics.box.mr:.3f}")
    print(f"mAP50     : {metrics.box.map50:.3f}")
    print(f"mAP50-95  : {metrics.box.map:.3f}")
    for class_id, ap50 in zip(metrics.box.ap_class_index, metrics.box.ap50):
        print(f"  {model.names[int(class_id)]:<13} mAP50 {ap50:.3f}")


if __name__ == "__main__":
    main()
