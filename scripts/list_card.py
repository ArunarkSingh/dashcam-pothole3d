import sys
from huggingface_hub import HfApi

api = HfApi()
repo = "CARD-Data/CARD-Germany-Batch1"
path = sys.argv[1] if len(sys.argv) > 1 else ""

items = list(api.list_repo_tree(repo, path_in_repo=path or None,
                                repo_type="dataset", recursive=False))
folders = [i.path for i in items if not hasattr(i, "size")]
files = [(i.path, i.size) for i in items if hasattr(i, "size")]

print(f"{path or '(root)'}: {len(folders)} folders, {len(files)} files")
for f in folders[:40]:
    print("  [dir] ", f)
for f, s in files[:20]:
    print(f"  {s / 1e6:9.1f} MB  {f}")
if len(files) > 20:
    print(f"  ... and {len(files) - 20} more files, "
          f"total {sum(s for _, s in files) / 1e9:.2f} GB")