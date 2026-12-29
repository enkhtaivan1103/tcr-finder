import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from .classifier import REJECT_CLASS


class RepertoireAnalyzer:
    """
    Compares a patient repertoire against a healthy baseline to find clones that
    are both expanded and predicted to be antigen-specific.

    Expansion is a ratio of two sampled frequencies, so on its own it says
    nothing about how much of the ratio is sampling noise: a clone seen once in
    the patient and never in a shallow baseline produces the same large index as
    a clone seen two thousand times, and in a repertoire of 10^5 clones a
    handful will do that by chance alone. Each clone therefore also carries a
    one-sided Fisher exact test of its read counts against the baseline's,
    Benjamini-Hochberg corrected across the clones tested, and clones below
    `min_count` reads are not tested at all — the test on one read is not
    wrong, it is just never significant, and leaving them in costs every other
    clone FDR power.

    What the two numbers are for: `expansion_index` is the effect size, and
    `expansion_q` is whether the effect survives the depth it was measured at.
    Neither replaces the other, so both are reported per clone, and ranking
    uses them in the way described on `identify_active_tcrs`.

    One baseline is one donor. Nothing here estimates between-donor variance,
    so a clone that is expanded against this baseline may be unremarkable
    against the next one, and the q-value is conditional on the comparison
    actually being made.
    """

    # A singleton cannot reach significance at any sequencing depth, so it is
    # recorded and left untested rather than spending FDR budget.
    MIN_COUNT = 2
    FDR_ALPHA = 0.05

    def __init__(self, classifier=None, min_count=MIN_COUNT,
                 fdr_alpha=FDR_ALPHA):
        self.classifier = classifier
        self.min_count = int(min_count)
        self.fdr_alpha = float(fdr_alpha)

    def calculate_expansion(self, patient_df, healthy_df):
        """
        Compute a per-clone expansion index (patient frequency / healthy
        frequency), with a significance test beside it. Operates on copies so
        the caller's frames are untouched.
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

        self._add_significance(comparison, int(pat_total), int(hel_total))

        return comparison.sort_values("expansion_index", ascending=False)

    def _add_significance(self, comparison, pat_total, hel_total):
        """Attach expansion_p / expansion_q / expansion_significant in place."""
        p = self._fisher_pvalues(
            comparison["count_patient"].to_numpy(),
            comparison["count_healthy"].to_numpy(),
            pat_total, hel_total)
        q = self._bh_qvalues(p)

        comparison["expansion_p"] = p
        comparison["expansion_q"] = q
        comparison["expansion_tested"] = ~np.isnan(p)
        comparison["expansion_significant"] = (
            np.where(np.isnan(q), False, q < self.fdr_alpha))
        # Evidence on a scale that orders the way significance does, for the
        # rank combination in `identify_active_tcrs`. -log10 of an exact
        # q-value can be inf when the test returns 0.0, so it is clipped to
        # the smallest representable double rather than left as inf.
        with np.errstate(divide="ignore", invalid="ignore"):
            comparison["expansion_evidence"] = -np.log10(
                np.clip(q, np.finfo(float).tiny, None))
        return comparison

    def _fisher_pvalues(self, pat_counts, hel_counts, pat_total, hel_total):
        """
        One-sided (greater) Fisher exact p per clone; NaN below `min_count`.

        The 2x2 table is this clone's reads against the rest of its own
        repertoire, in both donors, which is the comparison the ratio is
        already making — the test only adds the depth it was made at.

        A real repertoire has 10^4-10^6 clones but far fewer distinct count
        pairs, since most clones sit at a handful of reads, so tables are
        memoised by (patient count, healthy count). That is what keeps an exact
        test affordable here.
        """
        out = np.full(len(pat_counts), np.nan, dtype=float)
        cache = {}
        for i, (a, c) in enumerate(zip(pat_counts, hel_counts)):
            a, c = int(a), int(c)
            if a < self.min_count:
                continue
            key = (a, c)
            if key not in cache:
                table = [[a, pat_total - a], [c, hel_total - c]]
                result = fisher_exact(table, alternative="greater")
                # SciPy returns a result object with .pvalue; older releases
                # return a plain (oddsratio, p) tuple.
                cache[key] = float(
                    result.pvalue if hasattr(result, "pvalue") else result[1])
            out[i] = cache[key]
        return out

    @staticmethod
    def _bh_qvalues(p):
        """Benjamini-Hochberg across the tested clones; NaN stays NaN."""
        q = np.full(len(p), np.nan, dtype=float)
        tested = np.flatnonzero(~np.isnan(p))
        if tested.size == 0:
            return q

        pv = p[tested]
        order = np.argsort(pv, kind="stable")
        m = pv.size
        adjusted = pv[order] * m / np.arange(1, m + 1)
        # Enforce monotonicity from the largest p downwards, so a clone is
        # never reported as stronger evidence than a clone with a smaller p.
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        restored = np.empty(m, dtype=float)
        restored[order] = np.clip(adjusted, 0.0, 1.0)
        q[tested] = restored
        return q

    def identify_active_tcrs(self, patient_df, healthy_df, target_antigen=None):
        """
        Rank clones by expansion evidence combined with predicted specificity.

        `effectiveness_score` is the geometric mean of two percentile ranks
        within this repertoire — the clone's expansion evidence, and its
        specificity score — and is ordinal only. It replaced
        `log1p(expansion_index) * specificity`, which multiplied a read-count
        ratio by a probability: the product had no units, no calibration and no
        fixed exchange rate between its halves, so the gap between two clones
        invited a reading it could not support. Percentile ranks have the same
        content (an ordering) without the implied arithmetic, and the geometric
        mean keeps the ranking from being carried by one half alone — a clone
        has to do well on both.

        It is still a triage ordering for wet-lab follow-up. It is comparable
        within one run and not across runs, because a percentile is relative to
        the clones it was computed over.

        Untested clones (below `min_count`) take evidence percentile 0: no
        evidence rather than missing data, which puts them last without
        dropping the rows.
        """
        expanded = self.calculate_expansion(patient_df, healthy_df)

        if self.classifier is None:
            return expanded

        antigens = [c for c in getattr(self.classifier, "classes_", [])
                    if c != REJECT_CLASS]
        open_set = REJECT_CLASS in list(
            getattr(self.classifier, "classes_", []))

        # A model with one antigen and no background returns 1.0 for
        # everything, so scoring with it would fill the table with certainties
        # that say nothing about the clones. Rank on expansion alone and leave
        # the specificity columns empty, so the missing half of the ranking is
        # visible as missing. One antigen *with* a background is a real
        # binder-vs-background model and is scored normally.
        if len(antigens) < 2 and not open_set:
            expanded["specificity_score"] = np.nan
            expanded["best_antigen"] = None
            expanded["p_background"] = np.nan
            expanded["effectiveness_score"] = np.nan
            return expanded

        unique_cdr3 = expanded["cdr3"].tolist()
        spec_df = self.classifier.predict_specificity(unique_cdr3)
        spec_df = spec_df[~spec_df.index.duplicated(keep="first")]

        expanded = expanded.merge(
            spec_df, left_on="cdr3", right_index=True, how="left")

        antigen_cols = [c for c in spec_df.columns if c != REJECT_CLASS]
        if target_antigen and target_antigen in antigen_cols:
            expanded["specificity_score"] = expanded[target_antigen]
            expanded["best_antigen"] = target_antigen
        else:
            expanded["specificity_score"] = expanded[antigen_cols].max(axis=1)
            expanded["best_antigen"] = expanded[antigen_cols].idxmax(axis=1)

        # With a rejection class these columns no longer sum to 1, so the score
        # is the model's probability that the clone binds that antigen at all,
        # and the mass it withheld is reported beside it. Without one they do
        # sum to 1 and the score stays conditional on the clone binding one of
        # the trained antigens — `specificity_is_conditional` says which.
        expanded["p_background"] = (
            expanded[REJECT_CLASS] if open_set else np.nan)
        expanded["specificity_is_conditional"] = not open_set

        expanded["specificity_score"] = expanded["specificity_score"].fillna(0.0)
        expanded["effectiveness_score"] = self._combine_ranks(
            expanded["expansion_evidence"], expanded["specificity_score"])

        return expanded.sort_values("effectiveness_score", ascending=False)

    @staticmethod
    def _combine_ranks(evidence, specificity):
        """Geometric mean of two percentile ranks, in [0, 1]."""
        # An untested clone carries no evidence, so it takes the bottom of the
        # scale outright rather than a percentile among the other untested
        # ones, which would read as a weak result instead of no result.
        evidence_pct = evidence.rank(pct=True).fillna(0.0)
        spec_pct = specificity.rank(pct=True).fillna(0.0)
        return np.sqrt(evidence_pct * spec_pct)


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
