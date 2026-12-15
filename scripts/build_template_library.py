"""Build a reproducible printed-digit template library from a labeled run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from image_processing.image_io import read_image, write_image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.labels.read_text(encoding="utf-8"))
    records: list[dict[str, object]] = []
    source_id = args.labels.stem.replace("_printed", "")
    for position, digit in payload["labels"].items():
        row, col = (int(value) for value in position.split(","))
        source = args.run_dir / "cells" / "normalized" / f"r{row:02d}_c{col:02d}.png"
        if not source.is_file():
            raise FileNotFoundError(f"缺少归一化单元格：{source}")
        destination = args.output / str(digit) / f"{source_id}_r{row:02d}_c{col:02d}.png"
        write_image(destination, read_image(source))
        records.append(
            {
                "digit": int(digit),
                "row": row,
                "col": col,
                "file": str(destination.relative_to(args.output)),
            }
        )
    metadata = {
        "source_image": payload["source_image"],
        "split": payload["split"],
        "source_run": str(args.run_dir.resolve()),
        "template_count": len(records),
        "records": records,
    }
    (args.output / "metadata.json").parent.mkdir(parents=True, exist_ok=True)
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"模板库已建立：{args.output}（{len(records)} 张）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
