#!/usr/bin/env python3
"""評価結果CSV（`a_eval.py collect` 出力など）の集計・統計比較CLI（担当C）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flappy_exp.analyze import run_analysis  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="評価CSVの統計集計・ペアワイズ比較・衝突分析スクリプト")
    parser.add_argument("--input-csv", type=Path, required=True, help="a_eval.py collect 出力CSV等のパス")
    parser.add_argument("--out-dir", type=Path, required=True, help="集計CSV・summary.md の出力先ディレクトリ")
    parser.add_argument(
        "--course-dirs",
        type=Path,
        nargs="*",
        default=[ROOT / "data" / "courses", ROOT / "data" / "main"],
        help="編集土管ID照合用のコースJSONLディレクトリ",
    )
    args = parser.parse_args()

    manifest = run_analysis(args.input_csv, args.out_dir, course_dirs=args.course_dirs)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
