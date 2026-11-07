from huggingface_hub import hf_hub_download

print("Downloading HC3 dataset...")

file_path = hf_hub_download(
    repo_id="Hello-SimpleAI/HC3",
    filename="all.jsonl",
    repo_type="dataset"
)

print("Dataset downloaded successfully!")
print("File location:")
print(file_path)