"""担当B：採用する実行フォルダを、LINEで渡せる1つの圧縮ファイルにまとめる。

- 各実行フォルダから `run.json` と `model.zip` だけを、`runs/` からのフォルダ構成のまま入れる
  （受け取った人がリポジトリの直下で展開すると、`runs/<版>/<区分>/<モデル名>/<実行ID>/` にそのまま入る）。
- 一緒に `runs/handoff/<名前>/sha256sums.txt`（各ファイルの SHA-256）と `adopted_runs.csv`（採用する実行の一覧）を入れ、
  同じ2つを圧縮ファイルの隣にも書き出す（LINEで文字として送れるように）。
- `status=complete` でない実行、`model.zip` がない実行、区分が違う実行は入れない。
  同じモデル名（例 `base_seed0`）の実行が2つ以上見つかったら止める（採用する実行フォルダを直接指定する）。

使い方（作業フォルダで）：
  .venv/bin/python scripts/b_pack_runs.py --name b_v4_main_base runs/v4/main/base_seed0 runs/v4/main/base_seed1 ...
  .venv/bin/python scripts/b_pack_runs.py --name b_v4_main_base --stage base runs/v4/main
受け取った人（リポジトリの直下で）：
  tar xzf b_v4_main_base.tar.gz
  shasum -a 256 -c runs/handoff/b_v4_main_base/sha256sums.txt      # Linux は sha256sum -c
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_run_dirs(paths):
    found = []
    for p in paths:
        p = Path(p).resolve()
        if (p / "run.json").is_file():
            found.append(p)
        elif p.is_dir():
            found.extend(sorted(q.parent for q in p.rglob("run.json") if "handoff" not in q.parts))
        else:
            raise SystemExit(f"実行フォルダがありません: {p}")
    return sorted(set(found))


def main() -> int:
    ap = argparse.ArgumentParser(description="採用する実行フォルダを、LINEで渡せる圧縮ファイルにまとめる")
    ap.add_argument("paths", nargs="+", help="実行フォルダ、またはその上位フォルダ")
    ap.add_argument("--name", required=True, help="圧縮ファイルの名前（拡張子なし）。例 b_v4_main_base")
    ap.add_argument("--category", default="main", help="入れる区分（既定 main）")
    ap.add_argument("--stage", choices=["base", "branch"], default=None, help="入れる段階（指定しなければ両方）")
    ap.add_argument("--out-dir", default=str(REPO / "runs" / "handoff"), help="圧縮ファイルの出力先（既定は runs/handoff/、git管理外）")
    args = ap.parse_args()

    runs_root = (REPO / "runs").resolve()
    rows, files = [], []
    for d in find_run_dirs(args.paths):
        rec = json.loads((d / "run.json").read_text())
        if args.stage and rec.get("stage") != args.stage:
            continue
        name = rec.get("model_name")
        if rec.get("status") != "complete":
            raise SystemExit(f"{d}: 状態が complete ではありません（{rec.get('status')!r}）。入れません")
        if rec.get("category") != args.category:
            raise SystemExit(f"{d}: 区分が {rec.get('category')!r} です（{args.category!r} だけを入れる）")
        model = d / "model.zip"
        if not model.is_file():
            raise SystemExit(f"{d}: model.zip がありません")
        try:
            rel_dir = d.relative_to(runs_root.parent)
        except ValueError:
            raise SystemExit(f"{d}: リポジトリの runs/ の下にない実行フォルダは入れません")
        res = rec.get("result", {})
        rows.append(
            {
                "model_name": name,
                "stage": rec.get("stage"),
                "condition": rec.get("condition", "base" if rec.get("stage") == "base" else ""),
                "train_seed": rec.get("seeds", {}).get("train"),
                "category": rec.get("category"),
                "run_id": rec.get("run_id"),
                "config_id": rec.get("config", {}).get("config_id"),
                "git_commit": rec.get("git", {}).get("commit"),
                "num_timesteps": res.get("num_timesteps"),
                "n_updates": res.get("n_updates"),
                "base_run_id": (rec.get("base") or {}).get("run_id", ""),
                "model_sha256": sha256_file(model),
                "path": str(rel_dir),
            }
        )
        files += [rel_dir / "run.json", rel_dir / "model.zip"]

    if not rows:
        raise SystemExit("入れる実行がありません")
    names = [r["model_name"] for r in rows]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        lines = [f"  {n}: " + ", ".join(r["run_id"] for r in rows if r["model_name"] == n) for n in dups]
        raise SystemExit("同じモデル名の実行が複数あります。採用する実行フォルダを直接指定してください:\n" + "\n".join(lines))
    rows.sort(key=lambda r: (r["stage"] or "", r["condition"] or "", int(r["train_seed"])))

    sums = "".join(f"{sha256_file(REPO / f)}  {f}\n" for f in sorted(files))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    adopted = buf.getvalue()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / f"{args.name}.tar.gz"
    if tar_path.exists():
        raise SystemExit(f"同じ名前の圧縮ファイルがあります（上書きしません）: {tar_path}")
    hand = Path("runs") / "handoff" / args.name
    with tarfile.open(tar_path, "w:gz") as tar:
        for f in sorted(files):
            tar.add(REPO / f, arcname=str(f))
        for fname, text in (("sha256sums.txt", sums), ("adopted_runs.csv", adopted)):
            data = text.encode()
            info = tarfile.TarInfo(str(hand / fname))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    (out_dir / f"{args.name}.sha256sums.txt").write_text(sums)
    (out_dir / f"{args.name}.adopted_runs.csv").write_text(adopted)

    print(f"圧縮ファイル: {tar_path}（{tar_path.stat().st_size / 1024:.0f} KB、{len(rows)} 実行）")
    for r in rows:
        print(f"  {r['model_name']:<12} {r['run_id']}  steps={r['num_timesteps']}  sha256={r['model_sha256'][:12]}")
    print(f"一覧: {out_dir / (args.name + '.adopted_runs.csv')}\nSHA-256: {out_dir / (args.name + '.sha256sums.txt')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
