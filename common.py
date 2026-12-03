from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent
SOURCE = 'https://raw.githubusercontent.com/abhinavflac/laptops-specs-dataset/main/data/processed/laptops_cleaned.csv'
CAT = ['brand','device_category','cpu_brand','cpu_series','cpu_model','gpu_brand','gpu_model','gpu_type','os_name']
NUM = ['cpu_core_count','cpu_thread_count','ram_gb','storage_gb','display_width_px','display_height_px','display_size_inch','gpu_vram_gb','warranty_years']
FEATURES = CAT + NUM

def clean(df):
    df = df.copy()
    for c in CAT:
        df[c] = df[c].fillna('Unknown').astype(str).str.strip().replace('', 'Unknown')
    for c in NUM + ['price']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['model'] = df['model'].fillna('Unknown').astype(str)
    df = df.dropna(subset=['price','ram_gb','storage_gb'])
    df = df[(df.price > 0) & (df.ram_gb > 0) & (df.storage_gb > 0)]
    return df.drop_duplicates(subset=['model','price']+FEATURES).reset_index(drop=True)
