"""FastAPI application exposing verified offline M1-M4 artifacts for Explainable-NIDS."""

from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from explainable_nids.api.repository import (
    ArtifactUnavailableError,
    UnknownAllowlistedReportError,
    VerifiedArtifactRepository,
)
from explainable_nids.api.schemas import (
    ConfusionMatrixResponse,
    DatasetFilesResponse,
    DatasetLabelsResponse,
    DatasetSummaryResponse,
    FormulationParam,
    HealthResponse,
    ModelDetailResponse,
    ModelKeyParam,
    ModelsListResponse,
    OverviewResponse,
    ReportCategoryParam,
    ReportContentResponse,
    ReportDetailResponse,
    ReportFormatParam,
    ReportsListResponse,
    SplitsResponse,
    XaiExplorerResponse,
    XaiQualityResponse,
)
from explainable_nids.api.services.research_service import (
    InvalidRequestParameterError,
    ResearchApiService,
)

ALLOWED_LOCAL_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]


def _translate_error(exc: Exception) -> HTTPException:
    if isinstance(exc, UnknownAllowlistedReportError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, InvalidRequestParameterError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, ArtifactUnavailableError):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=500, detail=f"Unexpected backend error: {exc}")


def create_app(repo_root: Path | None = None) -> FastAPI:
    """Construct the Local Explainable-NIDS Research Backend FastAPI app."""
    app = FastAPI(
        title="Local Explainable-NIDS Research Backend",
        description=(
            "Offline FastAPI service exposing verified CICIDS2017 M1-M4 audit, split, "
            "class-capped model evaluation, and bounded XAI artifacts. Independent from SentinelSOC."
        ),
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_LOCAL_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    shared_repo = VerifiedArtifactRepository(repo_root=repo_root)

    def get_service() -> ResearchApiService:
        return ResearchApiService(shared_repo)

    @app.get("/api/health", response_model=HealthResponse)
    def read_health(service: ResearchApiService = Depends(get_service)) -> HealthResponse:
        try:
            return HealthResponse(**service.get_health())
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/overview", response_model=OverviewResponse)
    def read_overview(service: ResearchApiService = Depends(get_service)) -> OverviewResponse:
        try:
            return OverviewResponse(**service.get_overview())
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/dataset/summary", response_model=DatasetSummaryResponse)
    def read_dataset_summary(
        service: ResearchApiService = Depends(get_service),
    ) -> DatasetSummaryResponse:
        try:
            return DatasetSummaryResponse(**service.get_dataset_summary())
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/dataset/files", response_model=DatasetFilesResponse)
    def read_dataset_files(
        service: ResearchApiService = Depends(get_service),
    ) -> DatasetFilesResponse:
        try:
            return DatasetFilesResponse(**service.get_dataset_files())
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/dataset/labels", response_model=DatasetLabelsResponse)
    def read_dataset_labels(
        formulation: FormulationParam = Query(default="label_15"),
        service: ResearchApiService = Depends(get_service),
    ) -> DatasetLabelsResponse:
        try:
            return DatasetLabelsResponse(**service.get_dataset_labels(formulation))
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/splits", response_model=SplitsResponse)
    def read_splits(
        formulation: FormulationParam = Query(default="label_9"),
        service: ResearchApiService = Depends(get_service),
    ) -> SplitsResponse:
        try:
            return SplitsResponse(**service.get_splits(formulation))
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/models", response_model=ModelsListResponse)
    def read_models(
        formulation: FormulationParam = Query(default="label_9"),
        service: ResearchApiService = Depends(get_service),
    ) -> ModelsListResponse:
        try:
            return ModelsListResponse(**service.get_models(formulation))
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/models/{model_key}", response_model=ModelDetailResponse)
    def read_model_detail(
        model_key: ModelKeyParam,
        formulation: FormulationParam = Query(default="label_9"),
        service: ResearchApiService = Depends(get_service),
    ) -> ModelDetailResponse:
        try:
            return ModelDetailResponse(**service.get_model_detail(formulation, model_key))
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/models/{model_key}/confusion-matrix", response_model=ConfusionMatrixResponse)
    def read_model_confusion_matrix(
        model_key: ModelKeyParam,
        formulation: FormulationParam = Query(default="label_9"),
        service: ResearchApiService = Depends(get_service),
    ) -> ConfusionMatrixResponse:
        try:
            return ConfusionMatrixResponse(**service.get_confusion_matrix(formulation, model_key))
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/xai", response_model=XaiExplorerResponse)
    def read_xai_explorer(
        formulation: FormulationParam = Query(default="label_9"),
        model: ModelKeyParam = Query(default="xgboost"),
        instance: int = Query(default=0, ge=0),
        service: ResearchApiService = Depends(get_service),
    ) -> XaiExplorerResponse:
        try:
            return XaiExplorerResponse(**service.get_xai_explorer(formulation, model, instance))
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/xai/quality", response_model=XaiQualityResponse)
    def read_xai_quality(
        formulation: FormulationParam = Query(default="label_9"),
        model: ModelKeyParam | None = Query(default=None),
        service: ResearchApiService = Depends(get_service),
    ) -> XaiQualityResponse:
        try:
            return XaiQualityResponse(**service.get_xai_quality(formulation, model))
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/reports", response_model=ReportsListResponse)
    def read_reports(
        category: ReportCategoryParam = Query(default="all"),
        service: ResearchApiService = Depends(get_service),
    ) -> ReportsListResponse:
        try:
            return ReportsListResponse(**service.list_reports(category))
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/reports/{artifact_id}", response_model=ReportDetailResponse)
    def read_report_detail(
        artifact_id: str,
        service: ResearchApiService = Depends(get_service),
    ) -> ReportDetailResponse:
        try:
            return ReportDetailResponse(**service.get_report_detail(artifact_id))
        except Exception as exc:
            raise _translate_error(exc) from exc

    @app.get("/api/reports/{artifact_id}/content", response_model=ReportContentResponse)
    def read_report_content(
        artifact_id: str,
        format: ReportFormatParam = Query(default="md"),
        service: ResearchApiService = Depends(get_service),
    ) -> ReportContentResponse:
        try:
            return ReportContentResponse(**service.get_report_content(artifact_id, format))
        except Exception as exc:
            raise _translate_error(exc) from exc

    return app


app = create_app()
