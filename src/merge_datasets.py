"""데이터셋 여러 개를 하나로 합치고 클래스를 사고 / 비사고 2개로 통일한다 (v2).

- 데이터셋마다 클래스 표기가 달라(accident, Accident, non-accident, Non Accident, non_accident)
  같은 뜻의 이름을 하나로 모은다.
- 사고 · 비사고가 아닌 라벨(차량 종류 등)은 버리고, 남는 라벨이 없는 이미지는 제외한다.
- 파일 이름이 겹치지 않도록 앞에 데이터셋 번호(ds1_, ds2_ …)를 붙인다.

사용법:
    python src/merge_datasets.py --inputs datasets/ds1 datasets/ds2 --out datasets/combined
"""
import argparse
import os
import shutil

import yaml

# 클래스 이름 통일 표
CLASS_MAP = {
    "accident": "accident",
    "Accident": "accident",
    "non-accident": "non-accident",
    "Non Accident": "non-accident",
    "non_accident": "non-accident",
}
FINAL_CLASSES = ["accident", "non-accident"]
SPLITS = ["train", "valid", "test"]


def read_class_names(dataset_dir):
    """데이터셋의 data.yaml에서 클래스 이름 목록을 읽는다."""
    with open(os.path.join(dataset_dir, "data.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)["names"]


def build_index_map(original_names):
    """원래 클래스 번호 → 통일된 클래스 번호. 통일 대상이 아니면 표에 넣지 않는다."""
    index_map, excluded = {}, []
    for orig_idx, orig_name in enumerate(original_names):
        mapped = CLASS_MAP.get(orig_name)
        if mapped is None:
            excluded.append(orig_name)
            continue
        index_map[orig_idx] = FINAL_CLASSES.index(mapped)
    return index_map, excluded


def convert_label_lines(lines, index_map):
    """YOLO 라벨 줄의 클래스 번호를 바꾸고, 통일 대상이 아닌 라벨은 버린다."""
    new_lines = []
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        orig_cls = int(parts[0])
        if orig_cls not in index_map:
            continue
        new_lines.append(" ".join([str(index_map[orig_cls])] + parts[1:]))
    return new_lines


def merge(inputs, out_dir):
    for split in SPLITS:
        img_out = os.path.join(out_dir, split, "images")
        lbl_out = os.path.join(out_dir, split, "labels")
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        for ds_idx, ds_dir in enumerate(inputs, start=1):
            src_img = os.path.join(ds_dir, split, "images")
            src_lbl = os.path.join(ds_dir, split, "labels")
            if not os.path.exists(src_img):
                print(f"  dataset{ds_idx}: '{split}' 분할 없음, 건너뜀")
                continue

            index_map, excluded = build_index_map(read_class_names(ds_dir))
            if excluded and split == SPLITS[0]:
                print(f"  dataset{ds_idx}: 제외한 클래스 {excluded}")

            copied, skipped = 0, 0
            for fname in os.listdir(src_img):
                stem, _ = os.path.splitext(fname)
                lbl_path = os.path.join(src_lbl, stem + ".txt")

                new_lines = []
                if os.path.exists(lbl_path):
                    with open(lbl_path, encoding="utf-8") as f:
                        new_lines = convert_label_lines(f.readlines(), index_map)
                    if not new_lines:
                        # 사고 · 비사고 라벨이 하나도 남지 않은 이미지는 제외
                        skipped += 1
                        continue

                shutil.copy(os.path.join(src_img, fname), os.path.join(img_out, f"ds{ds_idx}_{fname}"))
                with open(os.path.join(lbl_out, f"ds{ds_idx}_{stem}.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(new_lines))
                copied += 1

            print(f"  dataset{ds_idx} [{split}]: {copied}장 포함, {skipped}장 제외(관련 클래스 없음)")

        print(f"{split} 통합 완료: 총 {len(os.listdir(img_out))}장")

    data_yaml = {
        "train": os.path.abspath(os.path.join(out_dir, "train", "images")),
        "val": os.path.abspath(os.path.join(out_dir, "valid", "images")),
        "test": os.path.abspath(os.path.join(out_dir, "test", "images")),
        "nc": len(FINAL_CLASSES),
        "names": FINAL_CLASSES,
    }
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, allow_unicode=True)
    print(f"통합 data.yaml 생성: {yaml_path}")
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="데이터셋 통합 · 클래스 통일")
    parser.add_argument("--inputs", nargs="+", required=True, help="합칠 데이터셋 폴더들")
    parser.add_argument("--out", default="datasets/combined")
    args = parser.parse_args()
    merge(args.inputs, args.out)


if __name__ == "__main__":
    main()
