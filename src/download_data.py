"""Roboflow Universe에서 학습 데이터셋을 내려받는다.

- API 키는 코드에 쓰지 않고 환경 변수 ROBOFLOW_API_KEY에서 읽는다.
  (Colab에서는 '보안 비밀'에 ROBOFLOW_API_KEY를 등록한 뒤 노트북이 환경 변수로 넘긴다.)
- v1은 데이터셋 1개, v2는 데이터셋 2개를 내려받는다.

사용법:
    python src/download_data.py --version v1 --out datasets
    python src/download_data.py --version v2 --out datasets
"""
import argparse
import os
import sys

# (워크스페이스, 프로젝트, 버전) — 출처와 라이선스는 README의 '데이터' 절 참고
DATASETS = {
    "ds1": ("accident-and-nonaccident", "accident-and-non-accident-label-image-dataset", 1),
    "ds2": ("cardetect-dgjts", "detection-accident-yb0lz-dvn82", 1),
}
VERSION_DATASETS = {"v1": ["ds1"], "v2": ["ds1", "ds2"]}


def main():
    parser = argparse.ArgumentParser(description="Roboflow 데이터셋 내려받기")
    parser.add_argument("--version", choices=["v1", "v2"], required=True)
    parser.add_argument("--out", default="datasets", help="내려받을 폴더")
    args = parser.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit("환경 변수 ROBOFLOW_API_KEY가 없습니다. 키를 환경 변수로 설정한 뒤 다시 실행하세요.")

    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    os.makedirs(args.out, exist_ok=True)
    for name in VERSION_DATASETS[args.version]:
        workspace, project, version = DATASETS[name]
        location = os.path.join(args.out, name)
        rf.workspace(workspace).project(project).version(version).download("yolo26", location=location)
        print(f"{name} 내려받기 완료: {location}")


if __name__ == "__main__":
    main()
