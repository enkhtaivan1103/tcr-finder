import numpy as np
import pandas as pd


class RepertoireAnalyzer:
    """
    Compares a patient repertoire against a healthy baseline to find clones that
    are both expanded and predicted to be antigen-specific.
    """

    def __init__(self, classifier=None):
        self.classifier = classifier

    def calculate_expansion(self, patient_df, healthy_df):
        """
        Compute a per-clone expansion index (patient frequency / healthy
        frequency). Operates on copies so the caller's frames are untouched.
        """
        for name, df in (("patient", patient_df), ("healthy", healthy_df)):
            for col in ("cdr3", "count"):
                if col not in df.columns:
                    raise ValueError(
                        f"{name} repertoire is missing the '{col}' column.")

        pat = patient_df[["cdr3", "count"]].copy()
        hel = healthy_df[["cdr3", "count"]].copy()

        # Collapse repeated clones so a CDR3 appears once per repertoire;
        # otherwise the merge below multiplies rows out combinatorially.
        pat = pat.groupby("cdr3", as_index=False)["count"].sum()
        hel = hel.groupby("cdr3", as_index=False)["count"].sum()

        pat_total = pat["count"].sum()
        hel_total = hel["count"].sum()
        if pat_total <= 0 or hel_total <= 0:
            raise ValueError("Repertoire counts must sum to a positive number.")

        pat["frequency"] = pat["count"] / pat_total
        hel["frequency"] = hel["count"] / hel_total

        comparison = pat.merge(hel, on="cdr3", how="left",
                               suffixes=("_patient", "_healthy"))
        comparison[["count_healthy", "frequency_healthy"]] = (
            comparison[["count_healthy", "frequency_healthy"]].fillna(0))

        # Floor the healthy frequency at one read below the limit of detection,
        # so clones absent from the baseline get a large but finite ratio
        # instead of one driven by an arbitrary epsilon.
        floor = 1.0 / hel_total
        denom = comparison["frequency_healthy"].clip(lower=floor)
        comparison["expansion_index"] = comparison["frequency_patient"] / denom

        return comparison.sort_values("expansion_index", ascending=False)

    def identify_active_tcrs(self, patient_df, healthy_df, target_antigen=None):
        """Rank clones by expansion combined with predicted specificity."""
        expanded = self.calculate_expansion(patient_df, healthy_df)

        if self.classifier is None:
            return expanded

        unique_cdr3 = expanded["cdr3"].tolist()
        spec_df = self.classifier.predict_specificity(unique_cdr3)
        spec_df = spec_df[~spec_df.index.duplicated(keep="first")]

        expanded = expanded.merge(
            spec_df, left_on="cdr3", right_index=True, how="left")

        antigen_cols = list(spec_df.columns)
        if target_antigen and target_antigen in antigen_cols:
            expanded["specificity_score"] = expanded[target_antigen]
            expanded["best_antigen"] = target_antigen
        else:
            expanded["specificity_score"] = expanded[antigen_cols].max(axis=1)
            expanded["best_antigen"] = expanded[antigen_cols].idxmax(axis=1)

        expanded["specificity_score"] = expanded["specificity_score"].fillna(0.0)
        expanded["effectiveness_score"] = (
            np.log1p(expanded["expansion_index"]) * expanded["specificity_score"])

        return expanded.sort_values("effectiveness_score", ascending=False)


if __name__ == "__main__":
    patient_data = pd.DataFrame({
        "cdr3": ["CASSLGETQYF", "CASSLAPGTTNEKLFF", "CASSYSLGYTF"],
        "count": [100, 50, 10],
    })
    healthy_data = pd.DataFrame({
        "cdr3": ["CASSLGETQYF", "CASSLAPGTTNEKLFF", "random_seq_1"],
        "count": [1, 10, 100],
    })
    analyzer = RepertoireAnalyzer()
    print(analyzer.identify_active_tcrs(patient_data, healthy_data))
