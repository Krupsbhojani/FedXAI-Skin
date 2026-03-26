import yaml
import numpy as np
import pathlib
from xai.fedxai import save_saliency_grid

cfg = yaml.safe_load(open("config.yaml"))
out = cfg["output_dir"]

for rnd in range(1, cfg["num_rounds"] + 1):
    maps, imgs = {}, {}
    for cid in range(cfg["num_clients"]):
        p = pathlib.Path(out) / "saliency" / f"client_{cid}_round_{rnd}.npy"
        ip = pathlib.Path(out) / "saliency" / f"client_{cid}_round_{rnd}_images.npy"
        if p.exists():
            maps[cid] = np.load(p)
        if ip.exists():
            imgs[cid] = np.load(ip)
    if maps:
        save_saliency_grid(maps, imgs if imgs else None, rnd, out)
        print(f"Round {rnd} regenerated")
