import os
from huggingface_hub import login
from datasets import load_dataset


cache_root = "./hf_cache"

os.environ["HF_HOME"] = cache_root
os.environ["HF_HUB_CACHE"] = os.path.join(cache_root, "hub")
os.environ["HF_DATASETS_CACHE"] = os.path.join(cache_root, "datasets")

os.environ["TMPDIR"] = os.path.join(cache_root, "tmp")
os.environ["TEMP"] = os.path.join(cache_root, "tmp")
os.environ["TMP"] = os.path.join(cache_root, "tmp")

# Ensure the directory exists
os.makedirs(os.environ["TMPDIR"], exist_ok=True)

print(f"Cache directory set to: {os.environ['HF_DATASETS_CACHE']}")

dataset = load_dataset(
    "ILSVRC/imagenet-1k", 
    revision="4603483700ee984ea9debe3ddbfdeae86f6489eb",
    trust_remote_code=True,
    cache_dir=os.environ["HF_DATASETS_CACHE"],
    num_proc=4
)

save_path = "./imagenet-1k-hf"
print(f"Saving to disk at: {save_path}")
dataset.save_to_disk(save_path)