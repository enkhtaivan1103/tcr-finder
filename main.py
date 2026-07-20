"""Command-line pipeline: load a TCR library, train, and rank patient clones.

The Streamlit app plus the FastAPI backend is the primary interface; this
script is a headless equivalent for batch runs.
"""
import argparse
import os

import pandas as pd

from src.classifier import TCRClassifier
from src.preprocessor import TCRPreprocessor
from src.repertoire_analyzer import RepertoireAnalyzer


def build_parser():
    p = argparse.ArgumentParser(description="Rank cancer-specific TCR candidates.")
    p.add_argument("--library", default="data/processed_tcr_library.csv",
                   help="CSV with cdr3 and epitope columns.")
    p.add_argument("--patient", help="CSV with cdr3 and count columns.")
    p.add_argument("--healthy", help="CSV with cdr3 and count columns.")
    p.add_argument("--out", default="data/active_tcr_candidates.csv")
    p.add_argument("--method", default="blosum62",
                   choices=["blosum62", "esm2", "physicochemical", "one-hot"])
    p.add_argument("--group-mode", default="cdr3", choices=["cdr3", "similarity"],
                   help="How to group sequences so related ones cannot span "
                        "the train/test split.")
    return p


def demo_repertoires():
    patient = pd.DataFrame({
        "cdr3": ["CASSLGETQYF", "CASSLAPGTTNEKLFF", "RANDOMSEQAA", "RANDOMSEQBB"],
        "count": [500, 50, 10, 5],
    })
    healthy = pd.DataFrame({
        "cdr3": ["CASSLGETQYF", "CASSLAPGTTNEKLFF", "RANDOMSEQAA", "RANDOMSEQCC"],
        "count": [2, 5, 100, 200],
    })
    return patient, healthy


def main():
    args = build_parser().parse_args()
    print("=== TCR Sequence Finder Pipeline ===")

    if not os.path.exists(args.library):
        raise SystemExit(
            f"Library not found: {args.library}\n"
            f"Build one with `python -m src.data_loader`, which downloads and "
            f"merges VDJdb and McPAS-TCR."
        )

    df = pd.read_csv(args.library)
    df_cleaned = TCRPreprocessor().clean_sequences(df)
    print(f"Loaded {len(df)} rows; {len(df_cleaned)} passed cleaning.")

    clf = TCRClassifier()
    classes, metrics = clf.train(
        df_cleaned, method=args.method, group_mode=args.group_mode)

    print(f"\nTrained on {metrics['n_samples']} sequences across "
          f"{metrics['n_classes']} antigens ({metrics['evaluation']}).")
    if metrics.get("accuracy") is None:
        print("  Held-out evaluation skipped.")
    else:
        print(f"  Accuracy      {metrics['accuracy']:.3f} "
              f"(majority baseline {metrics['majority_class_baseline']:.3f})")
        print(f"  Macro F1      {metrics['macro_f1']:.3f}")
        if metrics.get("roc_auc") is not None:
            print(f"  ROC-AUC       {metrics['roc_auc']:.3f}")

    if args.patient and args.healthy:
        patient = pd.read_csv(args.patient)
        healthy = pd.read_csv(args.healthy)
    else:
        print("\nNo repertoires supplied; using a small built-in demo pair.")
        patient, healthy = demo_repertoires()

    results = RepertoireAnalyzer(classifier=clf).identify_active_tcrs(patient, healthy)

    print("\n=== Top candidates ===")
    cols = ["cdr3", "expansion_index", "specificity_score", "effectiveness_score"]
    print(results[cols].head(10).to_string(index=False))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    results.to_csv(args.out, index=False)
    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
