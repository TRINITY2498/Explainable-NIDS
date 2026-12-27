import type {
  ApiConfusionMatrixResponse,
  ApiDatasetFilesResponse,
  ApiDatasetLabelsResponse,
  ApiDatasetSummaryResponse,
  ApiHealthResponse,
  ApiModelDetailResponse,
  ApiModelKey,
  ApiModelsListResponse,
  ApiOverviewResponse,
  ApiReportCategory,
  ApiReportContentResponse,
  ApiReportDetailResponse,
  ApiReportFormat,
  ApiReportsListResponse,
  ApiSplitsResponse,
  ApiTargetColumn,
  ApiXaiExplorerResponse,
  ApiXaiQualityResponse,
} from "../types/api";

export class ResearchApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ResearchApiError";
    this.status = status;
  }
}

async function fetchJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ResearchApiError(
      "Cannot reach Local Explainable-NIDS Research Backend at /api (ensure Uvicorn is running on 127.0.0.1:8000).",
      0
    );
  }

  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload?.detail) {
        detail = payload.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new ResearchApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export const researchApi = {
  getHealth: (signal?: AbortSignal) =>
    fetchJson<ApiHealthResponse>("/api/health", signal),

  getOverview: (signal?: AbortSignal) =>
    fetchJson<ApiOverviewResponse>("/api/overview", signal),

  getDatasetSummary: (signal?: AbortSignal) =>
    fetchJson<ApiDatasetSummaryResponse>("/api/dataset/summary", signal),

  getDatasetFiles: (signal?: AbortSignal) =>
    fetchJson<ApiDatasetFilesResponse>("/api/dataset/files", signal),

  getDatasetLabels: (formulation: ApiTargetColumn, signal?: AbortSignal) =>
    fetchJson<ApiDatasetLabelsResponse>(
      `/api/dataset/labels?formulation=${encodeURIComponent(formulation)}`,
      signal
    ),

  getSplits: (formulation: ApiTargetColumn, signal?: AbortSignal) =>
    fetchJson<ApiSplitsResponse>(
      `/api/splits?formulation=${encodeURIComponent(formulation)}`,
      signal
    ),

  getModels: (formulation: ApiTargetColumn, signal?: AbortSignal) =>
    fetchJson<ApiModelsListResponse>(
      `/api/models?formulation=${encodeURIComponent(formulation)}`,
      signal
    ),

  getModelDetail: (
    modelKey: ApiModelKey,
    formulation: ApiTargetColumn,
    signal?: AbortSignal
  ) =>
    fetchJson<ApiModelDetailResponse>(
      `/api/models/${encodeURIComponent(modelKey)}?formulation=${encodeURIComponent(formulation)}`,
      signal
    ),

  getConfusionMatrix: (
    modelKey: ApiModelKey,
    formulation: ApiTargetColumn,
    signal?: AbortSignal
  ) =>
    fetchJson<ApiConfusionMatrixResponse>(
      `/api/models/${encodeURIComponent(modelKey)}/confusion-matrix?formulation=${encodeURIComponent(formulation)}`,
      signal
    ),

  getXaiExplorer: (
    formulation: ApiTargetColumn,
    model: ApiModelKey,
    instance: number,
    signal?: AbortSignal
  ) =>
    fetchJson<ApiXaiExplorerResponse>(
      `/api/xai?formulation=${encodeURIComponent(formulation)}&model=${encodeURIComponent(
        model
      )}&instance=${instance}`,
      signal
    ),

  getXaiQuality: (
    formulation: ApiTargetColumn,
    model?: ApiModelKey,
    signal?: AbortSignal
  ) => {
    const query = model
      ? `formulation=${encodeURIComponent(formulation)}&model=${encodeURIComponent(model)}`
      : `formulation=${encodeURIComponent(formulation)}`;
    return fetchJson<ApiXaiQualityResponse>(`/api/xai/quality?${query}`, signal);
  },

  getReports: (category: ApiReportCategory, signal?: AbortSignal) =>
    fetchJson<ApiReportsListResponse>(
      `/api/reports?category=${encodeURIComponent(category)}`,
      signal
    ),

  getReportDetail: (artifactId: string, signal?: AbortSignal) =>
    fetchJson<ApiReportDetailResponse>(
      `/api/reports/${encodeURIComponent(artifactId)}`,
      signal
    ),

  getReportContent: (
    artifactId: string,
    format: ApiReportFormat,
    signal?: AbortSignal
  ) =>
    fetchJson<ApiReportContentResponse>(
      `/api/reports/${encodeURIComponent(artifactId)}/content?format=${encodeURIComponent(
        format
      )}`,
      signal
    ),
};
