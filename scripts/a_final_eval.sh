#!/usr/bin/env bash
# 担当A：最終評価（T1・T2・T3）を1回だけ行う。aiexp-14 のリポジトリ直下で実行する。
#   本番：base と条件A〜E（条件D＝D1 の D_seed*、条件E＝E_seed*）× seed 0〜4 → 担当Cに渡す収集CSV
#   参考：D14_seed*（改良ループから後で選んだ版。担当Cの集計には混ぜない）
# 前提：条件A・B・Cのモデル（担当Bの b_v4_main_branch.tar.gz）を展開し、SHA-256 を照合済みであること。
# 決定の記録：docs/extra/A_extra_teacher.md「最終テストに出す版の決定」（T を使う前に記録）。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=results/final
SETS="data/main/T1.json data/main/T2.json data/main/T3.json"
mkdir -p "$OUT/logs"
if [ -e "$OUT/adoption.csv" ]; then
  echo "すでに $OUT/adoption.csv があります。最終評価は1回だけなので、止めます。" >&2
  exit 1
fi

# 実行フォルダがそろっているかを先に確かめる（学習済みの30羽＋参考5羽）
missing=0
for s in 0 1 2 3 4; do
  for d in runs/v4/main/base_seed$s runs/v4/main/{A,B,C}_seed$s runs/extra/v4/main/{D,E,D14}_seed$s; do
    if ! ls "$d"/*/run.json >/dev/null 2>&1; then echo "見つかりません: $d" >&2; missing=1; fi
  done
done
[ "$missing" = 0 ] || exit 1

eval_one() {  # $1=seed $2=区分名(main|ref)
  local s=$1 kind=$2 runs
  if [ "$kind" = main ]; then
    runs="runs/v4/main/base_seed$s runs/v4/main/A_seed$s runs/v4/main/B_seed$s runs/v4/main/C_seed$s runs/extra/v4/main/D_seed$s runs/extra/v4/main/E_seed$s"
  else
    runs="runs/extra/v4/main/D14_seed$s"
  fi
  $PY scripts/a_eval.py run --runs $runs --sets $SETS --experiment-version v4 --category main --final-test \
    --eval-run-id "final-v4-${kind}-s$s" --out "$OUT/${kind}_s$s" > "$OUT/logs/${kind}_s$s.log" 2>&1
  echo "$kind s$s exit=$?"
}
export -f eval_one; export PY OUT SETS
printf '%s\n' "0 main" "1 main" "2 main" "3 main" "4 main" "0 ref" "1 ref" "2 ref" "3 ref" "4 ref" \
  | xargs -P 4 -L 1 bash -c 'eval_one $0 $1'

for s in 0 1 2 3 4; do
  $PY scripts/a_eval.py adopt --table "$OUT/adoption.csv" --manifest "$(ls "$OUT"/main_s$s/*manifest*.json | head -1)" \
    --reason "最終評価（1回だけ）。base と条件A〜E、seed $s"
  $PY scripts/a_eval.py adopt --table "$OUT/adoption_ref.csv" --manifest "$(ls "$OUT"/ref_s$s/*manifest*.json | head -1)" \
    --reason "最終評価（1回だけ）。参考の版 D14、seed $s"
done
$PY scripts/a_eval.py collect --table "$OUT/adoption.csv" --search "$OUT" --out "$OUT/collected_main.csv" \
  --require-conditions base A B C D E --require-seeds 0 1 2 3 4 --require-sets T1 T2 T3
$PY scripts/a_eval.py collect --table "$OUT/adoption_ref.csv" --search "$OUT" --out "$OUT/collected_ref.csv" \
  --require-conditions D14 --require-seeds 0 1 2 3 4 --require-sets T1 T2 T3
echo FINAL_DONE > "$OUT/done.txt"
