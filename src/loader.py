import pandas as pd
import os

URL = "https://raw.githubusercontent.com/cms-opendata-education/cms-jupyter-materials-english/master/Data/dielectron.csv"

def load_collision_data(cache_dir="data"):
    """Downloads and caches the CMS dielectron dataset locally."""
    os.makedirs(cache_dir, exist_ok=True)
    local_path = os.path.join(cache_dir, "dielectron.csv")
    
    if not os.path.exists(local_path):
        print("Fetching dataset from CMS Open Data repositories...")
        df = pd.read_csv(URL)
        df.to_csv(local_path, index=False)
    else:
        print("Loading dataset from local cache...")
        df = pd.read_csv(local_path)
    
    return df