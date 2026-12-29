import io
import os
import zipfile

import pandas as pd
import requests

# Every library frame this module emits carries these columns, so downstream
# code can ask for an alpha chain without first checking whether the source
# happened to record one. Rows sequenced without their partner chain leave the
# alpha fields empty; they are never filled with a stand-in, because the alpha
# CDR3 sits in the peptide-binding interface and an invented one silently
# changes both the predicted structure and any construct built from it.
LIBRARY_COLUMNS = (
    "cdr3", "peptide", "epitope", "mhc_allele", "mhc_class",
    "v_beta", "j_beta", "cdr3_alpha", "v_alpha", "j_alpha", "chain_pairing",
)

PAIRED = "paired"
BETA_ONLY = "beta-only"

# VDJdb marks a record that was sequenced without its partner chain with
# complex.id 0; everything else is a clonotype id shared by the TRA and TRB
# rows of one cell.
_UNPAIRED_IDS = {"0", "", "nan", "none", "<na>"}

# Everything downstream of the library is human: stitchr is invoked with
# species HUMAN, and the HLA tables and structure templates are human. Both
# VDJdb and McPAS ship mouse records — and VDJdb macaque ones — in the same
# file as the human ones, under column names nothing else in the pipeline
# reads. A mouse receptor that survives into the library is therefore not
# merely out of scope: its CDR3 is spliced onto human germline V and J genes
# the animal never carried, and the construct that comes out is reported with
# the same confidence as any other. So each source is filtered where it is
# read, and says how many rows it dropped.
_HUMAN_LABELS = {"homosapiens", "human", "homo sapiens"}


def _human_only(frame, column, label):
    """
    Keep the human rows of a multi-species source, reporting what went.

    A source that does not record species at all is left alone — its species is
    a property of the dataset, declared where the source is. A source that does
    record it but left a row blank is a different case: that row's species is
    unknown, and an unknown species cannot be assumed to be the one the rest of
    the pipeline is built for.
    """
    if column not in frame.columns:
        return frame

    values = frame[column].astype(str).str.strip().str.lower()
    keep = values.isin(_HUMAN_LABELS)
    dropped = int((~keep).sum())
    if dropped:
        names = sorted(set(frame.loc[~keep, column].dropna().astype(str)))
        shown = ", ".join(names[:4]) if names else "species not recorded"
        print(f"Dropped {dropped:,} non-human {label} rows ({shown}"
              f"{', …' if len(names) > 4 else ''}).")
    return frame[keep]


def merge_libraries(frames):
    """
    Combine library frames from several sources into one.

    The same CDR3-peptide pair is often recorded twice, once from a single-cell
    study that resolved both chains and once from bulk sequencing that did not.
    Keeping the paired copy costs nothing and is the difference between a clone
    that can be synthesised and one that cannot.
    """
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=LIBRARY_COLUMNS)

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.dropna(subset=['cdr3', 'peptide', 'epitope'])
    merged = merged.sort_values(
        "cdr3_alpha", key=lambda s: s.isna(), kind="stable")
    merged = merged.drop_duplicates(subset=['cdr3', 'peptide'])
    return merged.reset_index(drop=True)


class TCRDataLoader:
    """
    Downloads and parses TCR sequence data from public databases.
    """

    VDJDB_API_URL = "https://api.github.com/repos/antigenomics/vdjdb-db/releases/latest"
    # Dead: the host stopped resolving. Kept only to document what the file
    # used to be fetched from; McPAS is a manual download now.
    MCPAS_URL = "http://www.iacr.ua.ac.be/software-data/McPAS-TCR_raw.csv"
    MCPAS_SITE = "https://friedmanlab.weizmann.ac.il/McPAS-TCR/"

    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

    def download_file(self, url, filename):
        """Downloads a file with basic error handling."""
        path = os.path.join(self.data_dir, filename)
        if os.path.exists(path) and os.path.getsize(path) > 100:
            print(f"File {filename} already exists. Skipping download.")
            return path

        try:
            print(f"Downloading {filename} from {url}...")
            response = requests.get(url, stream=True, timeout=15)
            response.raise_for_status()

            with open(path, 'wb') as file:
                for data in response.iter_content(chunk_size=1024):
                    file.write(data)
            return path
        except Exception as e:
            print(f"Download failed for {url}: {e}")
            if os.path.exists(path):
                os.remove(path)
            raise e

    # --- Field cleaning ---------------------------------------------------

    @staticmethod
    def _clean_gene(value):
        """
        Return a single usable IMGT gene name, or None.

        stitchr needs one unambiguous gene per chain. Both databases record
        comma-separated candidate sets where the assignment was uncertain, and
        picking one of those arbitrarily would put a germline region the donor
        may not carry into a construct meant for synthesis.
        """
        if value is None:
            return None
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "unknown", "na"}:
            return None
        if "," in text or ";" in text:
            return None
        return text

    @staticmethod
    def _clean_cdr3(value):
        """Return a CDR3 amino-acid string, or None if the field is empty."""
        if value is None:
            return None
        text = str(value).strip().upper()
        if not text or text.lower() in {"nan", "none", "na"}:
            return None
        return text

    @classmethod
    def _finalise(cls, frame):
        """Give a frame the full library schema and label each row's pairing."""
        out = frame.reindex(columns=[c for c in LIBRARY_COLUMNS
                                     if c != "chain_pairing"])
        out["chain_pairing"] = out["cdr3_alpha"].notna().map(
            {True: PAIRED, False: BETA_ONLY})
        return out

    # --- VDJdb ------------------------------------------------------------

    def _pair_vdjdb(self, df):
        """
        Reshape VDJdb's one-row-per-chain layout into one row per clonotype.

        VDJdb stores the alpha and beta chains of a single cell as two rows
        sharing a complex.id. The beta row keyed the library historically and
        the alpha row was discarded, which left the alpha chain to be invented
        downstream. Here the beta row still keys each record — bulk repertoires
        are beta-only, so beta is the one chain always present — and the alpha
        chain is joined onto it where the database recorded one.
        """
        df = _human_only(df.copy(), "species", "VDJdb")

        if "gene" not in df.columns and "v.segm" in df.columns:
            df["gene"] = df["v.segm"].apply(
                lambda x: "TRB" if str(x).startswith("TRB") else "TRA")

        for col in ("cdr3", "antigen.epitope", "antigen.gene", "mhc.a",
                    "mhc.class", "v.segm", "j.segm", "complex.id", "gene"):
            if col not in df.columns:
                df[col] = None

        df["complex.id"] = df["complex.id"].astype(str).str.strip()
        is_paired_row = ~df["complex.id"].str.lower().isin(_UNPAIRED_IDS)

        beta = df[df["gene"] == "TRB"].copy()
        alpha = df[(df["gene"] == "TRA") & is_paired_row].copy()

        out = pd.DataFrame({
            "cdr3": beta["cdr3"].map(self._clean_cdr3),
            "peptide": beta["antigen.epitope"],
            "epitope": beta["antigen.gene"],
            "mhc_allele": beta["mhc.a"],
            "mhc_class": beta["mhc.class"],
            "v_beta": beta["v.segm"].map(self._clean_gene),
            "j_beta": beta["j.segm"].map(self._clean_gene),
        })

        # A complex.id identifies one cell, so a second alpha row under the
        # same id is a duplicate record rather than a second chain.
        alpha = alpha.drop_duplicates(subset="complex.id", keep="first")
        alpha = alpha.set_index("complex.id")
        keys = beta["complex.id"].where(is_paired_row.loc[beta.index])

        out["cdr3_alpha"] = keys.map(alpha["cdr3"]).map(self._clean_cdr3)
        out["v_alpha"] = keys.map(alpha["v.segm"]).map(self._clean_gene)
        out["j_alpha"] = keys.map(alpha["j.segm"]).map(self._clean_gene)

        # A handful of deposited TRA rows repeat their clonotype's beta CDR3
        # under an alpha V gene. The two chains recombine from disjoint loci
        # and cannot produce the same junction, so this is a deposition error,
        # and modelling it would fold a beta sequence as the alpha chain.
        mislabelled = out["cdr3_alpha"].notna() & (out["cdr3_alpha"] == out["cdr3"])
        out.loc[mislabelled, ["cdr3_alpha", "v_alpha", "j_alpha"]] = None
        if mislabelled.any():
            print(f"Dropped the alpha chain of {int(mislabelled.sum())} VDJdb "
                  f"records whose TRA row repeats the beta CDR3.")

        return self._finalise(out)

    def load_vdjdb(self):
        """Loads VDJdb data into a Pandas DataFrame from the latest GitHub release zip."""
        vdjdb_path = os.path.join(self.data_dir, "vdjdb.tsv")
        if os.path.exists(vdjdb_path) and os.path.getsize(vdjdb_path) > 1000:
            print("VDJdb already downloaded and extracted.")
        else:
            try:
                print("Fetching the latest VDJdb release info from GitHub...")
                response = requests.get(self.VDJDB_API_URL, timeout=10)
                response.raise_for_status()
                release_info = response.json()

                download_url = None
                for asset in release_info.get("assets", []):
                    if asset["name"].endswith(".zip"):
                        download_url = asset["browser_download_url"]
                        break

                if not download_url:
                    raise ValueError("Could not find a .zip asset in the latest VDJdb release.")

                print(f"Downloading VDJdb zip from {download_url} (this make take a minute)...")
                zip_response = requests.get(download_url, stream=True, timeout=120)
                zip_response.raise_for_status()

                print("Extracting VDJdb database...")
                with zipfile.ZipFile(io.BytesIO(zip_response.content)) as z:
                    target_file = None
                    for name in z.namelist():
                        if name == "vdjdb.slim.txt" or name == "vdjdb.txt":
                            target_file = name
                            if name == "vdjdb.slim.txt":
                                break

                    if not target_file:
                        raise ValueError("Could not find dataset file in the zip archive.")

                    with z.open(target_file) as f:
                        with open(vdjdb_path, "wb") as out_f:
                            out_f.write(f.read())
            except Exception as e:
                print(f"VDJdb loading failed: {e}")
                return pd.DataFrame(columns=LIBRARY_COLUMNS)

        try:
            # complex.id is an integer label, not a quantity: read as text so a
            # partially empty column does not arrive as floats that no longer
            # match between the alpha and beta rows.
            df = pd.read_csv(vdjdb_path, sep="\t", dtype={"complex.id": str},
                             low_memory=False)
            out = self._pair_vdjdb(df)
            n_paired = int((out["chain_pairing"] == PAIRED).sum())
            print(f"Loaded {len(out)} VDJdb beta records "
                  f"({n_paired} with the paired alpha chain).")
            return out
        except Exception as e:
            print(f"Failed to process VDJdb: {e}")
            return pd.DataFrame(columns=LIBRARY_COLUMNS)

    # --- McPAS ------------------------------------------------------------

    def load_mcpas(self):
        """
        Loads McPAS-TCR data into a Pandas DataFrame.

        The direct download this used to rely on is gone: the host no longer
        resolves and the database is served from a Shiny app with no static
        URL. Rather than spending a timeout on a dead name and printing a
        stack trace on every build, a missing file is reported as what it is —
        a manual download — with the address to get it from.
        """
        path = os.path.join(self.data_dir, "mcpas.csv")
        if not (os.path.exists(path) and os.path.getsize(path) > 100):
            print(f"McPAS-TCR not found at {path}. It is no longer directly "
                  f"downloadable: fetch the CSV from {self.MCPAS_SITE} and "
                  f"save it there. Continuing without it.")
            return pd.DataFrame(columns=LIBRARY_COLUMNS)

        try:
            df = pd.read_csv(path, encoding='ISO-8859-1', low_memory=False)
            df = _human_only(df, "Species", "McPAS-TCR")

            # McPAS keeps both chains of a clonotype in one row, so unlike
            # VDJdb nothing has to be joined — but the beta CDR3 is still what
            # keys the record, and rows without one cannot be used.
            if "CDR3.beta.aa" not in df.columns:
                raise ValueError("McPAS file has no CDR3.beta.aa column.")

            for col in ("CDR3.alpha.aa", "TRAV", "TRAJ", "TRBV", "TRBJ",
                        "Epitope.peptide", "Antigen.protein", "MHC"):
                if col not in df.columns:
                    df[col] = None

            out = pd.DataFrame({
                "cdr3": df["CDR3.beta.aa"].map(self._clean_cdr3),
                "peptide": df["Epitope.peptide"],
                "epitope": df["Antigen.protein"],
                "mhc_allele": df["MHC"],
                "mhc_class": None,
                "v_beta": df["TRBV"].map(self._clean_gene),
                "j_beta": df["TRBJ"].map(self._clean_gene),
                "cdr3_alpha": df["CDR3.alpha.aa"].map(self._clean_cdr3),
                "v_alpha": df["TRAV"].map(self._clean_gene),
                "j_alpha": df["TRAJ"].map(self._clean_gene),
            })
            out = self._finalise(out.dropna(subset=["cdr3"]))

            n_paired = int((out["chain_pairing"] == PAIRED).sum())
            print(f"Loaded {len(out)} McPAS-TCR beta records "
                  f"({n_paired} with the paired alpha chain).")
            return out
        except Exception as e:
            print(f"Failed to parse {path}: {e}")
            return pd.DataFrame(columns=LIBRARY_COLUMNS)

    # --- Merge ------------------------------------------------------------

    def get_merged_dataset(self):
        """Merges multiple databases into one cleaned dataset."""
        vdjdb = self.load_vdjdb()
        mcpas = self.load_mcpas()

        merged = merge_libraries([vdjdb, mcpas])
        if merged.empty:
            print("No data loaded from any database!")
            return merged

        n_paired = int((merged["chain_pairing"] == PAIRED).sum())
        print(f"Merged dataset contains {len(merged)} unique CDR3-peptide pairs, "
              f"{n_paired} of them with a paired alpha chain.")
        return merged

if __name__ == "__main__":
    # Built from the same source list the app offers, so the library on disk
    # and a rebuild inside the app contain the same records. Imported here
    # rather than at module scope because library_sources imports this module.
    from .library_sources import DEFAULT_SOURCES, load_selected_sources

    dataset, report = load_selected_sources(DEFAULT_SOURCES)

    print()
    for entry in report:
        if entry["ok"]:
            print(f"  {entry['label']}: {entry['rows']:,} records, "
                  f"{entry['paired']:,} with the paired alpha chain")
        else:
            # A source that did not load is named with the reason, because a
            # library built from two of three sources is otherwise
            # indistinguishable from one built from all three.
            print(f"  {entry['label']}: not loaded — {entry['message']}")

    if dataset.empty:
        print("\nNo data loaded from any database!")
    else:
        n_paired = int((dataset["chain_pairing"] == PAIRED).sum())
        dataset.to_csv("data/processed_tcr_library.csv", index=False)
        print(f"\nSaved data/processed_tcr_library.csv: {len(dataset):,} unique "
              f"CDR3-peptide pairs, {n_paired:,} of them with a paired alpha "
              f"chain.")
