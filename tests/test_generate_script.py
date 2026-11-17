"""コースセット一括生成スクリプトの動作確認テスト。"""

from scripts.generate_course_sets import run_generation
from flappy_exp.courses import load_courses_jsonl


def test_run_generation_smoke(tmp_path):
    """小規模本数で全4セット（P1, P2-train, P2-test, M）の生成・重複ゼロ検査・マニフェスト出力を確認する。"""
    manifest = run_generation(tmp_path, scale_counts=0.05)
    assert manifest["cross_set_duplicates"] == 0
    assert len(manifest["sets"]) == 4

    expected = {
        "P1.jsonl": (5, 20, 0),
        "P2-train.jsonl": (5, 20, 3),
        "P2-test.jsonl": (5, 50, 10),
        "M.jsonl": (1, 50, 10),
    }
    for fname, (cnt, length, edits) in expected.items():
        recs = load_courses_jsonl(tmp_path / fname)
        assert len(recs) == cnt
        for r in recs:
            assert r.length == length
            assert len(r.edited_pipe_ids) == edits
            assert r.passability_verified is True
