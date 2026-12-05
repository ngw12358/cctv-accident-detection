"""설정 파일(configs/v1.yaml, v2.yaml)대로 YOLO26m을 학습한다.

- 단계가 여러 개면(v2) 앞 단계의 최고 가중치(best.pt)를 이어받아 다음 단계를 학습한다.

사용법:
    python src/train.py --config configs/v1.yaml --data datasets/ds1/data.yaml
    python src/train.py --config configs/v2.yaml --data datasets/combined/data.yaml
"""
import argparse
import os

import yaml
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="사고 감지 모델 학습")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="data.yaml 경로")
    parser.add_argument("--project", default="runs/accident")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    weights = cfg["model"]
    for stage in cfg["stages"]:
        model = YOLO(weights)
        params = {**cfg.get("common", {}), **{k: v for k, v in stage.items() if k != "name"}}
        model.train(
            data=args.data,
            project=args.project,
            name=stage["name"],
            device=args.device,
            exist_ok=True,
            **params,
        )
        # 다음 단계는 이번 단계의 최고 가중치에서 시작
        weights = os.path.join(model.trainer.save_dir, "weights", "best.pt")
        print(f"[{stage['name']}] 완료 → {weights}")

    print(f"최종 가중치: {weights}")


if __name__ == "__main__":
    main()
