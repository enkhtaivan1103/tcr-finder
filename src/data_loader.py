import os
import pandas as pd
import requests
import zipfile
import io

class TCRDataLoader:
    """
    Downloads and parses TCR sequence data from public databases.
    """
    
    VDJDB_API_URL = "https://api.github.com/repos/antigenomics/vdjdb-db/releases/latest"
    MCPAS_URL = "http://www.iacr.ua.ac.be/software-data/McPAS-TCR_raw.csv" # Might be offline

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
                return pd.DataFrame()

        try:
            df = pd.read_csv(vdjdb_path, sep="\t")
            if 'gene' not in df.columns and 'v.seg' in df.columns:
                df['gene'] = df['v.seg'].apply(lambda x: 'TRB' if str(x).startswith('TRB') else 'TRA')
            
            if 'gene' in df.columns:
                df = df[df['gene'] == 'TRB']
            
            # Select required columns
            # vdjdb sometimes renames columns, so handle standard ones:
            req_cols = ['cdr3', 'antigen.epitope', 'antigen.gene', 'mhc.a', 'mhc.class']
            for c in req_cols:
                if c not in df.columns:
                    # Provide empty fallback for missing metadata columns
                    df[c] = "Unknown"
                    
            df = df[req_cols]
            # VDJdb: antigen.epitope is the peptide sequence, antigen.gene is the name.
            df.columns = ['cdr3', 'peptide', 'epitope', 'mhc_allele', 'mhc_class']
            
            print(f"Loaded {len(df)} VDJdb records (TRB only).")
            return df
        except Exception as e:
            print(f"Failed to process VDJdb: {e}")
            return pd.DataFrame()

    def load_mcpas(self):
        """Loads McPAS-TCR data into a Pandas DataFrame."""
        try:
            path = self.download_file(self.MCPAS_URL, "mcpas.csv")
            df = pd.read_csv(path, encoding='ISO-8859-1')
            df = df[df['Chain'] == 'TRB']
            df = df[['CDR3.beta.aa', 'Epitope.peptide', 'Antigen.protein', 'MHC']]
            # McPAS: Epitope.peptide is the sequence, Antigen.protein is the name.
            df.columns = ['cdr3', 'peptide', 'epitope', 'mhc_allele']
            print(f"Loaded {len(df)} McPAS-TCR records (TRB only).")
            return df
        except Exception as e:
            print(f"Failed to load McPAS (site may be offline): {e}")
            return pd.DataFrame()

    def get_merged_dataset(self):
        """Merges multiple databases into one cleaned dataset."""
        vdjdb = self.load_vdjdb()
        mcpas = self.load_mcpas()
        
        dataframes = []
        if not vdjdb.empty: dataframes.append(vdjdb)
        if not mcpas.empty: dataframes.append(mcpas)
        
        if not dataframes:
            print("No data loaded from any database!")
            return pd.DataFrame(columns=['cdr3', 'peptide', 'epitope', 'mhc_allele'])
            
        merged = pd.concat(dataframes, ignore_index=True)
        merged = merged.dropna(subset=['cdr3', 'peptide', 'epitope'])
        merged = merged.drop_duplicates(subset=['cdr3', 'peptide'])
        
        print(f"Merged dataset contains {len(merged)} unique CDR3-peptide pairs.")
        return merged

if __name__ == "__main__":
    loader = TCRDataLoader()
    dataset = loader.get_merged_dataset()
    if not dataset.empty:
        dataset.to_csv("data/processed_tcr_library.csv", index=False)
        print("Processed dataset saved to data/processed_tcr_library.csv")

