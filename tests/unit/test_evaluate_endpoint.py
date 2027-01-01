"""Tests unitaires endpoint `/evaluate` — §4.

search_fn injectée (aucun index, aucun Ollama) ; valeurs de métriques
recalculées à la main ; artefacts CSV/MD dans tmp_path.
"""

import csv
import json
import math
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "backend" / "evaluation"))
sys.path.insert(0, str(_ROOT / "backend" / "api"))

import evaluate_service as eval_mod  # noqa: E402
import main  # noqa: E402


def _write_gt(path: Path) -> None:
    rows = [
        {
            "id": "Q1",
            "question": "question un",
            "category": "semantic",
            "relevant_chunks": ["a"],
            "relevance_scores": {"a": 2, "b": 1},
        },
        {
            "id": "Q2",
            "question": "question deux",
            "category": "keyword",
            "relevant_chunks": ["c"],
            "relevance_scores": {"c": 2},
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _fake_search(question: str, mode: str, top_k: int) -> list[str]:
    return {
        "dense": ["a"],
        "sparse": ["c"],
        "hybrid": ["a", "c"],
        "hybrid_rerank": ["c", "a"],
    }[mode][:top_k]


def _service(tmp_path: Path, **overrides) -> eval_mod.EvaluateService:
    gt = tmp_path / "gt.jsonl"
    _write_gt(gt)
    config = eval_mod.EvaluateConfig(
        gt_path=gt,
        csv_path=tmp_path / "results_detailed.csv",
        md_path=tmp_path / "summary_table.md",
        retry_sleep=0.0,
        **overrides,
    )
    return eval_mod.EvaluateService(search_fn=_fake_search, config=config)


def test_run_hand_computed_metrics_and_aggregation(tmp_path: Path):
    result = _service(tmp_path).run()
    assert result.n_questions == 2
    assert result.k == 5
    s = result.summary
    # Q1 dense : recall 1.0 ; ndcg = 2/log2(2) / (2 + 1/log2(3))
    q1_dense_ndcg = 2 / (2 + 1 / math.log2(3))
    assert s["dense|semantic"]["recall@5"] == 1.0
    assert s["dense|semantic"]["ndcg@5"] == pytest.approx(q1_dense_ndcg, abs=1e-3)
    # Q1 sparse : recall 0, ndcg 0 (chunk hors scores)
    assert s["sparse|semantic"]["recall@5"] == 0.0
    assert s["sparse|semantic"]["ndcg@5"] == 0.0
    # Q2 sparse : parfait -> 1.0 / 1.0
    assert s["sparse|keyword"]["recall@5"] == 1.0
    assert s["sparse|keyword"]["ndcg@5"] == pytest.approx(1.0)
    # hybrid Q2 : c en position 2 -> 2/log2(3) / 2
    assert s["hybrid|keyword"]["ndcg@5"] == pytest.approx(
        (2 / math.log2(3)) / 2, abs=1e-3
    )
    # global dense = moyenne(Q1 dense, Q2 dense) : recall (1+0)/2
    assert s["dense|ALL"]["recall@5"] == pytest.approx(0.5)
    assert s["dense|ALL"]["n"] == 2
    # Nouvelles métriques Phase 9.3 : precision@5, mrr@5, hit_rate@5
    # Q1 dense : ["a"] vs relevant ["a"] -> precision 1/5=0.2, mrr 1.0, hit 1.0
    assert s["dense|semantic"]["precision@5"] == pytest.approx(0.2)
    assert s["dense|semantic"]["mrr@5"] == pytest.approx(1.0)
    assert s["dense|semantic"]["hit_rate@5"] == pytest.approx(1.0)
    # Q1 sparse : ["c"] vs relevant ["a"] -> rien de pertinent -> 0.0 / 0.0 / 0.0
    assert s["sparse|semantic"]["precision@5"] == pytest.approx(0.0)
    assert s["sparse|semantic"]["mrr@5"] == pytest.approx(0.0)
    assert s["sparse|semantic"]["hit_rate@5"] == pytest.approx(0.0)
    # Q2 sparse : ["c"] vs relevant ["c"] -> parfait
    assert s["sparse|keyword"]["precision@5"] == pytest.approx(0.2)
    assert s["sparse|keyword"]["mrr@5"] == pytest.approx(1.0)
    assert s["sparse|keyword"]["hit_rate@5"] == pytest.approx(1.0)
    # hybrid Q2 : ["a","c"] vs relevant ["c"] -> precision 1/5=0.2, mrr 1/2=0.5, hit 1.0
    assert s["hybrid|keyword"]["precision@5"] == pytest.approx(0.2)
    assert s["hybrid|keyword"]["mrr@5"] == pytest.approx(0.5)
    assert s["hybrid|keyword"]["hit_rate@5"] == pytest.approx(1.0)
    # hybrid_rerank Q1 : ["c","a"] vs relevant ["a"] -> a en position 2
    assert s["hybrid_rerank|semantic"]["hit_rate@5"] == pytest.approx(1.0)
    # MRR@5 = 1/rang du 1er pertinent = 1/2 = 0.5 (a en position 2)
    # NDCG@5 = DCG/IDCG : DCG = 2/log2(3) (gain 2 en pos.2) ; IDCG = 2/log2(2)+1/log2(3)
    #           (ordre idéal {a:2, b:1}) -> 1.2619/2.6309 = 0.4796
    assert s["hybrid_rerank|semantic"]["mrr@5"] == pytest.approx(0.5)
    assert s["hybrid_rerank|semantic"]["ndcg@5"] == pytest.approx(
        (2 / math.log2(3)) / (2 + 1 / math.log2(3)), abs=1e-3
    )
    # hybrid_rerank Q2 : ["c","a"] vs relevant ["c"] -> c en position 1
    assert s["hybrid_rerank|keyword"]["mrr@5"] == pytest.approx(1.0)
    assert s["hybrid_rerank|keyword"]["hit_rate@5"] == pytest.approx(1.0)
    # global hybrid_rerank : moyenne(Q1, Q2)
    assert s["hybrid_rerank|ALL"]["hit_rate@5"] == pytest.approx(1.0)
    assert s["hybrid_rerank|ALL"]["n"] == 2
    # global dense : moyenne(Q1 dense 0.2, Q2 dense 0.0)
    assert s["dense|ALL"]["precision@5"] == pytest.approx(0.1)
    assert s["dense|ALL"]["mrr@5"] == pytest.approx(0.5)
    assert s["dense|ALL"]["hit_rate@5"] == pytest.approx(0.5)
    # Phase 9.4 : latences p50/p95 présentes dans mode|ALL
    assert "latency_p50_ms" in s["dense|ALL"]
    assert "latency_p95_ms" in s["dense|ALL"]
    assert "latency_p50_ms" in s["sparse|ALL"]
    assert "latency_p50_ms" in s["hybrid|ALL"]


def test_artifacts_csv_and_md(tmp_path: Path):
    config_overrides = {}
    service = _service(tmp_path, **config_overrides)
    result = service.run()
    rows = list(
        csv.reader(Path(result.csv_path).read_text(encoding="utf-8").splitlines())
    )
    assert rows[0] == [
        "q_id",
        "category",
        "mode",
        "recall@5",
        "ndcg@5",
        "precision@5",
        "mrr@5",
        "hit_rate@5",
        "latency_ms",
        "retrieved_chunk_ids",
    ]
    assert len(rows) == 1 + 2 * 4  # 2 questions × 4 modes
    # Vérifier une ligne de données a bien les 10 colonnes
    assert len(rows[1]) == 10
    md = Path(result.md_path).read_text(encoding="utf-8")
    assert "| Mode | Catégorie |" in md
    assert "dense" in md and "hybrid" in md and "hybrid_rerank" in md and "sparse" in md
    assert "Recall@5" in md and "NDCG@5" in md
    assert "Precision@5" in md and "MRR@5" in md and "Hit Rate@5" in md
    # Phase 9.4 : section latences dans le MD
    assert "Latences de retrieval" in md
    assert "p50 ms" in md and "p95 ms" in md


def test_retries_on_transient_failure(tmp_path: Path):
    gt = tmp_path / "gt.jsonl"
    _write_gt(gt)
    calls = {"n": 0}

    def flaky(question: str, mode: str, top_k: int) -> list[str]:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("Ollama 500 transitoire")
        return _fake_search(question, mode, top_k)

    config = eval_mod.EvaluateConfig(
        gt_path=gt,
        csv_path=tmp_path / "d.csv",
        md_path=tmp_path / "s.md",
        max_retries=3,
        retry_sleep=0.0,
    )
    result = eval_mod.EvaluateService(search_fn=flaky, config=config).run()
    assert result.n_questions == 2
    assert calls["n"] > 2  # au moins un retry réellement effectué


def test_hard_failure_after_retries(tmp_path: Path):
    gt = tmp_path / "gt.jsonl"
    _write_gt(gt)

    def always_fail(question: str, mode: str, top_k: int) -> list[str]:
        raise RuntimeError("down")

    config = eval_mod.EvaluateConfig(
        gt_path=gt,
        csv_path=tmp_path / "d.csv",
        md_path=tmp_path / "s.md",
        retry_sleep=0.0,
    )
    with pytest.raises(RuntimeError):
        eval_mod.EvaluateService(search_fn=always_fail, config=config).run()


def test_invalid_gt_line_rejected(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "X1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        eval_mod.load_questions(bad)


def test_endpoint_with_injected_service(tmp_path: Path):
    service = _service(tmp_path)
    main.app.state.evaluate_service = service
    try:
        client = TestClient(main.app)
        resp = client.post("/evaluate", json={"dataset": "frozen"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["n_questions"] == 2
        assert body["k"] == 5
        assert "dense|ALL" in body["summary"]
        assert "hybrid_rerank|ALL" in body["summary"]
        assert body["csv_path"].endswith("results_detailed.csv")
        assert body["duration_s"] >= 0
        # dataset invalide -> validation FastAPI 422
        assert client.post("/evaluate", json={"dataset": "magic"}).status_code == 422
    finally:
        main.app.state.evaluate_service = None


def test_frozen_dataset_paths_exist():
    assert eval_mod.DEFAULT_GT.exists(), "jeu gelé introuvable"
    assert eval_mod.DEFAULT_GT_SET_B.exists(), "set B introuvable"
