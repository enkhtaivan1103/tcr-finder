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
    p.add_argument("--background", metavar="CSV",
                   help="CSV with a cdr3 column of sequences not known to bind "
                        "any trained antigen (a healthy repertoire, OLGA "
                        "recombinants). These become the specificity model's "
                        "rejection class, so its probabilities no longer have "
                        "to add up to 1 across the antigens and a non-binder "
                        "can score low on all of them. Without it the "
                        "specificity score stays conditional on the clone "
                        "binding one of the antigens at all.")
    p.add_argument("--min-count", type=int, default=2,
                   help="Clones below this many patient reads are reported but "
                        "not significance-tested.")
    p.add_argument("--fdr", type=float, default=0.05,
                   help="Benjamini-Hochberg FDR level for the expansion test.")
    return p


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

    background = None
    if args.background:
        background = pd.read_csv(args.background)["cdr3"].dropna().astype(str).tolist()
        print(f"Rejection class: {len(set(background))} distinct background CDR3s.")
    else:
        print("No --background given: the specificity score will be conditional "
              "on the clone binding one of the trained antigens.")

    clf = TCRClassifier()
    classes, metrics = clf.train(
        df_cleaned, method=args.method, group_mode=args.group_mode,
        background_cdr3s=background)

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
        if metrics.get("open_set"):
            print(f"  Open set      {metrics['n_background']} background rows")
            if metrics.get("antigen_macro_f1") is not None:
                print(f"  Antigen F1    {metrics['antigen_macro_f1']:.3f} "
                      f"(antigens only, excluding the rejection class)")
            if metrics.get("background_recall") is not None:
                print(f"  Background    {metrics['background_recall']:.3f} "
                      f"recall, {metrics['antigen_reject_rate']:.3f} of real "
                      f"binders rejected")

    # Both files or nothing. This used to fall back to a hardcoded pair whose
    # overlap with the library was the only reason the ranking produced
    # anything — the top candidates were the two clones written into the demo,
    # printed under the same heading as a real result.
    if not (args.patient and args.healthy):
        raise SystemExit(
            "Candidate ranking needs --patient and --healthy, each a CSV with "
            "`cdr3` and `count` columns from a sequenced repertoire.\n"
            "There is no built-in demo pair: an expansion index is a "
            "measurement, and a generated repertoire only returns whatever "
            "clones were planted in it.")
    patient = pd.read_csv(args.patient)
    healthy = pd.read_csv(args.healthy)

    results = RepertoireAnalyzer(
        classifier=clf, min_count=args.min_count,
        fdr_alpha=args.fdr).identify_active_tcrs(patient, healthy)

    n_tested = int(results["expansion_tested"].sum())
    n_sig = int(results["expansion_significant"].sum())
    print(f"\n{n_tested} of {len(results)} clones had enough reads to test; "
          f"{n_sig} are expanded at FDR {args.fdr:g}.")
    if n_sig == 0 and n_tested:
        print("  No clone's expansion survives correction at this sequencing "
              "depth, so the ordering below is not evidence of expansion.")

    print("\n=== Top candidates ===")
    cols = ["cdr3", "expansion_index", "expansion_q", "specificity_score",
            "effectiveness_score"]
    if "p_background" in results:
        cols.insert(4, "p_background")
    print(results[cols].head(10).to_string(index=False))
    print("\neffectiveness_score is a within-run triage ordering (geometric "
          "mean of the expansion-evidence and specificity percentiles), not a "
          "quantity — see RepertoireAnalyzer.identify_active_tcrs.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    results.to_csv(args.out, index=False)
    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
