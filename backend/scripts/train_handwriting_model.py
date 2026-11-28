"""
Recovera AI: Prescription Image OCR + NLP Evaluation Script
----------------------------------------------------------
Evaluates the live local OCR + NLP extraction pipelines over rendered
prescription images from GROUND_TRUTH_BENCHMARK_CORPUS using:
1. Approach 1: PaddleOCR on raw rendered image + rule parser
2. Approach 2: OpenCV (CLAHE + adaptive binarization) + PaddleOCR + rule parser
3. Approach 3: OpenCV preprocessed PaddleOCR + NLPMedicalExtractor

Computes real Character Error Rate (CER), Word Error Rate (WER), entity
Precision/Recall/F1, Exact Match, and wall-clock latency (ms), and writes
the audit report to backend/app/ml/handwriting_model/handwriting_ocr_eval.json.
"""

import json
import sys
import datetime as dt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.ml.ocr_evaluation_service import MedicalOCREvaluationService

OUT_DIR = BASE_DIR / "app" / "ml" / "handwriting_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_REPORT_PATH = OUT_DIR / "handwriting_ocr_eval.json"


def run_evaluation() -> dict:
    report = MedicalOCREvaluationService.evaluate_benchmark_suite()
    report["evaluated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    EVAL_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 70)
    print("RECOVERA AI: RENDERED PRESCRIPTION OCR + NLP EVALUATION")
    print("=" * 70)
    for key, summary in report.get("approaches", {}).items():
        print(
            f"{key}: CER={summary.get('avg_cer')} | WER={summary.get('avg_wer')} | "
            f"F1={summary.get('f1_score')} | Latency={summary.get('avg_latency_ms')} ms"
        )
    print(f"Saved evaluation report to {EVAL_REPORT_PATH}")
    return report


if __name__ == "__main__":
    run_evaluation()
