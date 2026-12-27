# Local Explainable-NIDS Research Backend API (`docs/api.md`)

**Service Name:** `Local Explainable-NIDS Research Backend`  
**Mode:** Offline read-only research API (`live_monitoring_enabled = false`, independent from *SentinelSOC*).  
**Default Bind:** `127.0.0.1:8000` (CORS allowed exclusively for `http://127.0.0.1:5173` and `http://localhost:5173`; GET-only).

## Startup Commands

```powershell
cd "E:\Explainable NIDS"
.\.venv\Scripts\python.exe -m uvicorn explainable_nids.api.app:app --host 127.0.0.1 --port 8000
```

Vite proxies `/api/*` requests from `http://127.0.0.1:5173` to `http://127.0.0.1:8000` via `dashboard/vite.config.ts`.

---

## Implemented Endpoints

| Endpoint | Query / Path Parameters | Description |
| :--- | :--- | :--- |
| `GET /api/health` | — | Verifies M1C cleaning, M2A splits, all 6 M3 models, all 6 M4 XAI runs, `verifiedSnapshot.json` currency (`current` / `outdated` / `missing` / `invalid`), and host RAM via `psutil`. |
| `GET /api/overview` | — | Returns audited/cleaned totals (`2,830,743`), stage statuses (distinguishing M2A from partially validated M2B), 4-group schema contract, limitations, and snapshot state. |
| `GET /api/dataset/summary` | — | Returns M1B/M1C provenance, duplicates (`exact_raw_global`, `feature_matching_global`, `feature_conflicting_global`), `±inf`/`NaN` counts, float32 precision stats, and peak RSS. |
| `GET /api/dataset/files` | — | Returns per-file row counts, encodings, duplicate counts, and `Fwd Header Length` identical checks across the 8 CSVs. |
| `GET /api/dataset/labels` | `formulation` (`label_15` \| `label_9`) | Returns canonical 15-class or 9-family counts alongside M2A train/test split counts and rare-class flags (`< 100` rows). |
| `GET /api/splits` | `formulation` (`label_9` \| `label_15`) | Returns validated M2A split manifest (`lineage_overlap_count = 0`) and row-only separation caveat. |
| `GET /api/models` | `formulation` (`label_9` \| `label_15`) | Returns M3 class-capped subset (`2,000`/`500`) comparison metrics across `rf`, `xgboost`, `mlp`. |
| `GET /api/models/{model_key}` | `model_key` (`rf` \| `xgboost` \| `mlp`), `formulation` | Returns full model metadata, training configuration, per-class metrics, and retained/removed feature lists. |
| `GET /api/models/{model_key}/confusion-matrix` | `model_key`, `formulation` | Returns labeled confusion matrix (`matrix` + `labels`). |
| `GET /api/xai` | `formulation`, `model` (`rf` \| `xgboost` \| `mlp`), `instance` (`int >= 0`) | Returns Global SHAP Top-10, local SHAP & LIME attributions, `Jaccard@5`/`@10`, and additivity for the selected test instance. |
| `GET /api/xai/quality` | `formulation`, optional `model` | Returns TreeSHAP additivity (explicitly `unavailable` for MLP), SHAP–LIME Jaccard agreement, multi-seed LIME stability, and perturbation stability. |
| `GET /api/reports` | `category` (`all` \| `audit` \| `cleaning` \| `split` \| `experiment`) | Lists strict allowlisted reports on disk. |
| `GET /api/reports/{artifact_id}` | `artifact_id` (allowlisted ID) | Returns report metadata, file sizes, and SHA-256 checksums (`404` for unknown IDs). |
| `GET /api/reports/{artifact_id}/content` | `artifact_id`, `format` (`md` \| `json`) | Bounded read (`<= 262,144` bytes) of allowlisted report text (`404` on unknown IDs/path traversal/unavailable formats). |

---

## Validation & Security Rules

- **Strict Parameter Validation:** Unknown `formulation`, `model_key`, or `category` values return `422 Unprocessable Content`. Out-of-bounds `instance` indices return `400 Bad Request`.
- **No Arbitrary Path Access:** Reports are resolved strictly via `ALLOWLISTED_REPORT_MAP` inside `repository.py`; user input never constructs filesystem paths directly, and path escape guards enforce `repo_root` containment.
- **No Fabricated Zeros:** Missing or invalid M1–M4 artifacts cause `/api/health` to return `status: "degraded"` and affected endpoints to raise `HTTP 503 Service Unavailable`.
- **Snapshot Currency Detection:** `/api/health` compares `dashboard/src/data/verifiedSnapshot.json` against live `CURRENT_RUN.json`, `CURRENT_SPLIT.json`, `CURRENT_MODEL.json`, and `CURRENT_XAI.json` pointers (`npm run sync-snapshot` regenerates the offline snapshot if outdated).
