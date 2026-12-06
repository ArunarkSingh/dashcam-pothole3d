import time
import torch
from vggt.models.vggt import VGGT

dev = "cuda"
t = time.time()
model = VGGT.from_pretrained("facebook/VGGT-1B")
model.aggregator.to(dtype=torch.bfloat16)   # big transformer: half precision
model = model.to(dev).eval()                # heads stay in full precision
print(f"loaded in {time.time() - t:.0f}s, weights use {torch.cuda.memory_allocated() / 1e9:.2f} GB")

for n in [2, 4, 7]:
    torch.cuda.reset_peak_memory_stats()
    x = torch.rand(n, 3, 518, 518, device=dev)  # images stay 32-bit
    t = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x)
    torch.cuda.synchronize()
    print(f"{n} frames: {time.time() - t:.1f}s, "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, "
          f"depth shape {tuple(out['depth'].shape)}")