"""Tests for Local Explainable-NIDS Research Backend FastAPI endpoints, validation, and security."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from explainable_nids.api.app import create_app


def _copy_minimal_repo_for_failure_tests(tmp_path: Path) -> Path:
    """Create a tiny isolated copy of configs/ and reports/ for missing/outdated artifact tests."""
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    shutil.copy2("pyproject.toml", root / "pyproject.toml")
    shutil.copy2("configs/paths.yaml", root / "configs" / "paths.yaml")
    shutil.copy2("configs/label_mapping.yaml", root / "configs" / "label_mapping.yaml")
    (root / "data" / "processed").mkdir(parents=True)
    return root


def test_real_repo_health_overview_and_dataset_endpoints() -> None:
    """Verify live read-only FastAPI endpoints against real verified M1-M4 repository artifacts."""
    client = TestClient(create_app())

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["service_name"] == "Local Explainable-NIDS Research Backend"
    assert health["mode"] == "offline_research_api"
    assert health["live_monitoring_enabled"] is False
    assert health["status"] == "ok"
    assert health["artifacts"]["cleaning_valid"] is True
    assert health["artifacts"]["models_valid_count"] == 6
    assert health["artifacts"]["xai_valid_count"] == 6
    assert health["snapshot"]["status"] == "current"

    r_over = client.get("/api/overview")
    assert r_over.status_code == 200
    over = r_over.json()
    assert over["audited_rows"] == 2_830_743
    assert over["cleaned_rows"] == 2_830_743
    assert over["models_completed"] == 6
    assert over["xai_completed"] == 6
    assert any(st["milestone"] == "M2B" and st["status"] == "pending" for st in over["pipeline_stages"])

    r_ds = client.get("/api/dataset/summary")
    assert r_ds.status_code == 200
    ds = r_ds.json()
    assert ds["total_raw_rows"] == 2_830_743
    assert ds["model_feature_count"] == 77
    assert ds["float32_conversion"]["total_overflow_count"] == 0

    r_files = client.get("/api/dataset/files")
    assert r_files.status_code == 200
    assert r_files.json()["file_count"] == 8

    for form, expected_len in (("label_15", 15), ("label_9", 9)):
        r_lbl = client.get(f"/api/dataset/labels?formulation={form}")
        assert r_lbl.status_code == 200
        assert len(r_lbl.json()["labels"]) == expected_len

        r_sp = client.get(f"/api/splits?formulation={form}")
        assert r_sp.status_code == 200
        assert r_sp.json()["row_counts"]["lineage_overlap_count"] == 0


def test_real_repo_models_xai_and_reports_endpoints() -> None:
    """Verify M3 model details/CM, M4 XAI explorer/quality, and allowlisted report endpoints."""
    client = TestClient(create_app())

    for form in ("label_9", "label_15"):
        r_models = client.get(f"/api/models?formulation={form}")
        assert r_models.status_code == 200
        mdata = r_models.json()
        assert mdata["sampling_mode"] == "class_capped_subset"
        assert len(mdata["models"]) == 3

        r_rf = client.get(f"/api/models/rf?formulation={form}")
        assert r_rf.status_code == 200
        assert len(r_rf.json()["per_class"]) == (9 if form == "label_9" else 15)

        r_cm = client.get(f"/api/models/rf/confusion-matrix?formulation={form}")
        assert r_cm.status_code == 200
        cm = r_cm.json()
        assert len(cm["matrix"]) == len(cm["labels"])

    r_xai = client.get("/api/xai?formulation=label_9&model=rf&instance=1")
    assert r_xai.status_code == 200
    xai = r_xai.json()
    assert xai["selected_instance_index"] == 1
    assert xai["selected_instance"]["instance_index"] == 1
    assert xai["additivity"]["status"] == "passed"
    assert len(xai["selected_instance"]["shap_top_features"]) == 10
    assert len(xai["selected_instance"]["lime_top_features"]) == 10

    r_q = client.get("/api/xai/quality?formulation=label_9&model=mlp")
    assert r_q.status_code == 200
    q = r_q.json()
    mlp_entry = next(e for e in q["entries_for_formulation"] if e["model_key"] == "mlp")
    assert mlp_entry["additivity"]["available"] is False
    assert mlp_entry["additivity"]["status"] == "unavailable"

    r_reps = client.get("/api/reports?category=all")
    assert r_reps.status_code == 200
    assert r_reps.json()["total_count"] >= 6

    r_det = client.get("/api/reports/audit-report")
    assert r_det.status_code == 200
    assert "md" in r_det.json()["available_formats"]

    r_cont = client.get("/api/reports/audit-report/content?format=md")
    assert r_cont.status_code == 200
    assert "2830743" in r_cont.json()["content"]


def test_invalid_parameters_and_report_path_security() -> None:
    """Reject unknown formulations, models, out-of-range instances, and disallowed report IDs."""
    client = TestClient(create_app())

    assert client.get("/api/dataset/labels?formulation=invalid").status_code == 422
    assert client.get("/api/models/svm?formulation=label_9").status_code == 422
    assert client.get("/api/reports?category=unknown").status_code == 422
    assert client.get("/api/xai?formulation=label_9&model=rf&instance=-1").status_code == 422
    assert client.get("/api/xai?formulation=label_9&model=rf&instance=99").status_code == 400

    # Strict allowlist blocks unknown IDs, path traversal, and unavailable formats
    assert client.get("/api/reports/does-not-exist").status_code == 404
    assert client.get("/api/reports/..%2F..%2Fpyproject.toml/content?format=md").status_code == 404
    assert client.get("/api/reports/demo-runbook/content?format=json").status_code == 404

    # CORS allows localhost Vite origin and does not allow untrusted external origins
    r_cors_ok = client.get("/api/health", headers={"Origin": "http://127.0.0.1:5173"})
    assert r_cors_ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"
    r_cors_bad = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r_cors_bad.headers


def test_missing_and_outdated_artifact_and_snapshot_detection(tmp_path: Path) -> None:
    """Backend cleanly reports degraded/503 when artifacts are missing and detects stale/invalid snapshot."""
    iso_root = _copy_minimal_repo_for_failure_tests(tmp_path)
    client = TestClient(create_app(repo_root=iso_root))

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "degraded"
    assert h["artifacts"]["cleaning_valid"] is False
    assert h["snapshot"]["status"] == "missing"

    # Endpoints must return 503 error instead of fabricating zero metrics
    assert client.get("/api/dataset/summary").status_code == 503
    assert client.get("/api/models?formulation=label_9").status_code == 503
    assert client.get("/api/xai?formulation=label_9&model=rf&instance=0").status_code == 503

    # Corrupt snapshot JSON -> health flags snapshot.status == 'invalid'
    snap_path = iso_root / "dashboard" / "src" / "data" / "verifiedSnapshot.json"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_text("{broken json", encoding="utf-8")
    (iso_root / "data" / "processed" / "CURRENT_RUN.json").write_text(
        json.dumps({"active_run_id": "run_x", "manifest_sha256": "abc"}), encoding="utf-8"
    )
    h2 = client.get("/api/health").json()
    assert h2["snapshot"]["status"] in ("invalid", "outdated")
