from huggingface_hub import hf_hub_download
import pandas as pd

# Download the parquet file directly
file_path = hf_hub_download(
    repo_id="McAuley-Lab/Amazon-Reviews-2023",
    filename="raw/review_categories/All_Beauty.jsonl",
    repo_type="dataset"
)

# Load as pandas dataframe
df = pd.read_json(file_path, lines=True)
print(df.iloc[0])