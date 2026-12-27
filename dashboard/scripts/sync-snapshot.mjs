import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DASHBOARD_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(DASHBOARD_DIR, "..");

function readJson(relPath) {
  const fullPath = path.join(REPO_ROOT, relPath);
  return JSON.parse(fs.readFileSync(fullPath, "utf-8"));
}

function summarizeAudit(audit) {
  const summary = audit.dataset_summary;
  const dupRaw = audit.duplicates.exact_raw_record_duplicates.global;
  const dupMatch = audit.duplicates.model_feature_vector_duplicates.matching_label_duplicates.global;
  const dupConflict =
    audit.duplicates.model_feature_vector_duplicates.conflicting_label_feature_groups.global;

  return {
    canonicalRelease: audit.provenance?.canonical_release ?? "CICIDS2017_MachineLearningCVE",
    fileCount: summary.file_count,
    totalRows: summary.total_rows,
    chunkSize: summary.chunk_size,
    anyFwdHeaderLengthDiscrepancy: summary.any_fwd_header_length_discrepancy,
    totalUnmappedRows: audit.labels.total_unmapped_rows,
    columnsWithInf: summary.columns_with_inf,
    columnsWithNanBeforeInf: summary.columns_with_nan_before_inf,
    columnsWithNegativeValues: summary.columns_with_negative_values,
    constantFeatureCandidates: summary.constant_feature_candidates,
    rareClassesUnder100: audit.labels.rare_classes_under_100_rows,
    canonical15Counts: audit.labels.canonical_15,
    family9Counts: audit.labels.family_9,
    duplicates: {
      exactRawGlobal: {
        groups: dupRaw.duplicate_groups,
        excessRows: dupRaw.excess_duplicate_rows,
        totalRowsInGroups: dupRaw.total_rows_in_duplicate_groups,
      },
      featureMatchingGlobal: {
        groups: dupMatch.duplicate_groups,
        excessRows: dupMatch.excess_duplicate_rows,
        totalRowsInGroups: dupMatch.total_rows_in_duplicate_groups,
      },
      featureConflictingGlobal: {
        groups: dupConflict.conflicting_groups,
        rows: dupConflict.conflicting_rows,
      },
    },
    memoryUsage: audit.memory_usage,
    files: audit.files.map((f) => ({
      filename: f.filename,
      encoding: f.encoding,
      fileSizeBytes: f.file_size_bytes,
      rowCount: f.row_count,
      columnCount: f.column_count,
      fwdHeaderLengthIdentical: Boolean(f.fwd_header_length_check?.is_identical),
      rawDuplicateGroupsFile: f.exact_raw_record_duplicates?.within_file?.duplicate_groups ?? 0,
      rawExcessRowsFile: f.exact_raw_record_duplicates?.within_file?.excess_duplicate_rows ?? 0,
    })),
  };
}

function summarizeCleaning(clean, currentRun) {
  return {
    activeRunId: currentRun.active_run_id,
    manifestSha256: currentRun.manifest_sha256,
    rowCounts: clean.row_counts,
    modelFeatureCount: clean.schema.model_feature_columns.length,
    schemaGroups: {
      modelFeatureCount: clean.schema.model_feature_columns.length,
      targetColumns: clean.schema.target_columns,
      metadataColumns: clean.schema.metadata_columns,
      lineageColumns: clean.schema.lineage_columns,
    },
    missingAndInf: clean.missing_and_inf_summary,
    float32Conversion: {
      totalOverflowCount: clean.float32_conversion.total_overflow_count,
      totalUnderflowToZeroCount: clean.float32_conversion.total_underflow_to_zero_count,
      globalMaxAbsPrecisionLoss: clean.float32_conversion.global_max_abs_precision_loss,
      globalMaxRelPrecisionLoss: clean.float32_conversion.global_max_rel_precision_loss,
    },
    memoryUsage: clean.memory_usage,
    filesByName: Object.fromEntries(
      clean.files.map((f) => [
        f.filename,
        {
          sourceFileId: f.source_file_id,
          cleanedFeatureRows: f.cleaned_features_row_count,
          cleanedMetadataRows: f.cleaned_metadata_row_count,
        },
      ])
    ),
  };
}

function summarizeSplit(split) {
  return {
    splitRunId: split.split_run_id,
    taskName: split.task_name,
    targetColumn: split.split_parameters.target_column,
    datasetRunId: split.dataset_run_id,
    randomState: split.split_parameters.random_state,
    testSize: split.split_parameters.test_size,
    rowCounts: split.row_counts,
    observedClasses: split.observed_classes,
    rareClasses: split.rare_classes,
    classDistribution: split.class_distribution,
    peakRssMb: split.memory_usage.peak_rss_mb,
    executionTimeSec: split.execution_time_sec,
  };
}

function summarizeModelComparison(targetColumn, comparison) {
  const enrichedModels = comparison.models.map((row) => {
    const ev = readJson(`artifacts/models/${targetColumn}/${row.model_key}/evaluation.json`);
    const meta = readJson(`artifacts/models/${targetColumn}/${row.model_key}/model_metadata.json`);
    return {
      ...row,
      selectedFeatureCount: meta.selected_feature_count,
      inputFeatureCount: meta.input_feature_count,
      removedZeroVarianceFeatures: meta.removed_zero_variance_features,
      perClass: ev.per_class,
      confusionMatrixLabels: ev.confusion_matrix_labels,
      confusionMatrix: ev.confusion_matrix,
    };
  });

  return {
    targetColumn: comparison.target_column,
    datasetRunId: comparison.dataset_run_id,
    splitRunId: comparison.split_run_id,
    samplingMode: comparison.sampling_mode,
    trainCapPerClass: comparison.train_cap_per_class,
    testCapPerClass: comparison.test_cap_per_class,
    trainRowCount: comparison.train_row_count,
    testRowCount: comparison.test_row_count,
    methodologyNote: comparison.methodology_note,
    models: enrichedModels,
  };
}

function summarizeXai(xaiAgg) {
  const entries = xaiAgg.results.map((summary) => {
    const base = `artifacts/xai/${summary.target_column}/${summary.model_key}`;
    const shapLocal = readJson(`${base}/shap_local_explanations.json`);
    const limeLocal = readJson(`${base}/lime_local_explanations.json`);
    const jaccard = readJson(`${base}/jaccard_agreement.json`);
    const jaccardByIdx = Object.fromEntries(
      jaccard.per_instance.map((p) => [p.instance_index, p])
    );

    const instances = shapLocal.instances.map((shapInst, idx) => {
      const limeInst = limeLocal.instances[idx];
      const jac = jaccardByIdx[shapInst.instance_index];
      return {
        instanceIndex: shapInst.instance_index,
        sourceFileId: shapInst.source_file_id,
        sourceRowNumber: shapInst.source_row_number,
        trueLabel: shapInst.true_label,
        predictedLabel: shapInst.predicted_label,
        predictedProbability: shapInst.predicted_probability,
        expectedBaseValue: shapInst.expected_base_value,
        shapTopFeatures: shapInst.top_features,
        limeTopFeatures: limeInst.top_features,
        jaccardAt5: jac.jaccard_at_5,
        jaccardAt10: jac.jaccard_at_10,
        overlap5: jac.overlap_5,
        overlap10: jac.overlap_10,
      };
    });

    return {
      xaiRunId: summary.xai_run_id,
      modelRunId: summary.model_run_id,
      modelKey: summary.model_key,
      modelDisplayName: summary.model_display_name,
      targetColumn: summary.target_column,
      samplingMode: summary.sampling_mode,
      explainedInstanceCount: summary.explained_instance_count,
      backgroundSampleCount: summary.background_sample_count,
      mlpBackgroundSampleCount: summary.mlp_background_sample_count,
      limeNumSamples: summary.lime_num_samples,
      retainedFeatureCount: summary.retained_feature_count,
      shapMethod: summary.shap_method,
      additivity: summary.additivity,
      jaccardAgreement: summary.jaccard_agreement,
      stability: summary.stability,
      topGlobalFeatures: summary.top_global_features,
      perClassSummary: summary.per_class_summary,
      peakRssMb: summary.memory_usage.peak_rss_mb,
      executionTimeSec: summary.execution_time_sec,
      instances,
    };
  });

  return {
    generatedAtUtc: xaiAgg.generated_at_utc,
    scope: xaiAgg.scope,
    requestedCount: xaiAgg.requested_count,
    completedCount: xaiAgg.completed_count,
    incomplete: xaiAgg.incomplete,
    entries,
  };
}

function main() {
  const audit = readJson("reports/tables/data_audit_report.json");
  const clean = readJson("reports/tables/cleaning_summary.json");
  const currentCleanRun = readJson("data/processed/CURRENT_RUN.json");
  const split9 = readJson("reports/tables/split_label_9_summary.json");
  const split15 = readJson("reports/tables/split_label_15_summary.json");
  const comp9 = readJson("reports/tables/model_comparison_label_9.json");
  const comp15 = readJson("reports/tables/model_comparison_label_15.json");
  const xaiAgg = readJson("reports/tables/xai_quality_summary.json");

  const snapshot = {
    snapshotMode: "Verified Local Experiment Snapshot — Not Live Backend",
    generatedBy: "dashboard/scripts/sync-snapshot.mjs",
    audit: summarizeAudit(audit),
    cleaning: summarizeCleaning(clean, currentCleanRun),
    splits: {
      label_9: summarizeSplit(split9),
      label_15: summarizeSplit(split15),
    },
    modelComparisons: {
      label_9: summarizeModelComparison("label_9", comp9),
      label_15: summarizeModelComparison("label_15", comp15),
    },
    xai: summarizeXai(xaiAgg),
  };

  const outPath = path.join(DASHBOARD_DIR, "src", "data", "verifiedSnapshot.json");
  fs.writeFileSync(outPath, `${JSON.stringify(snapshot, null, 2)}\n`, "utf-8");
  console.log(`Wrote verified snapshot to ${path.relative(REPO_ROOT, outPath)}`);
}

main();
