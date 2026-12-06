# Explainable-NIDS — Research & XAI Inspection Dashboard (Visual Prototype)

Standalone React + Vite + TypeScript frontend prototype for visualizing CICIDS2017 data audit/cleaning manifests, ML model benchmarks (Random Forest, XGBoost, MLP), TreeSHAP/LIME explanations, explanation stability, and SHAP–LIME Jaccard agreement.

> **Scope Notice:** This is strictly a **Research & XAI Inspection Dashboard** (not a SOC platform) and remains completely independent from *SentinelSOC*. No backend is connected yet, and no simulated detections or fabricated metrics are displayed.

## Setup & Local Run (Windows PowerShell)

```powershell
cd "E:\Explainable NIDS\dashboard"
npm install
npm run dev
```

Open the local URL printed by Vite (default: `http://127.0.0.1:5173/`).

## Production Build Verification

```powershell
cd "E:\Explainable NIDS\dashboard"
npm run build
```
