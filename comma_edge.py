import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from hydra.utils import instantiate
from PIL import Image


class CommaEdge(torch.utils.data.Dataset):
    def __init__(
        self,
        data_root,
        split_manifest,
        split,
        model_config,
        preprocess,
        camera_pixel_bounds,
        num_future_steps,
        time_step,
        frame_offsets,
        **kwargs,
    ):
        if (
            model_config.tokens_per_history_traj != 57
            or num_future_steps != 64
            or time_step != 0.1
            or list(frame_offsets) != [-2.0, -1.0, -0.5, -0.1, 0.0]
        ):
            raise ValueError("Incompatible sampling config")
        self.bounds = {1: list(camera_pixel_bounds[1])}
        self.pre = instantiate(preprocess, _partial_=True)(model_config=model_config)
        raw = Path(split_manifest).read_bytes()
        self.split_manifest_sha256 = hashlib.sha256(raw).hexdigest()
        files = json.loads(raw)["files"]
        group = "train" if split == "train" else "validation"
        self.index = []
        routes = {"train": set(), "validation": set()}
        for name, (n, digest) in files.items():
            routes[name.split("/")[0]].add(Path(name).stem.split("-")[0])
            if name.startswith(group + "/"):
                path = Path(data_root) / name
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(name)
                self.index.extend((path, i) for i in range(n))
        if not self.index or routes["train"] & routes["validation"]:
            raise ValueError("Invalid split")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        path, j = self.index[i]
        with pq.ParquetFile(path) as f:
            row = f.read_row_group(j).to_pylist()[0]
        images = np.stack(
            [
                np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
                for b in row["frames_jpeg"]
            ]
        )
        ts = torch.tensor(row["timestamps_us"], dtype=torch.long)
        t = int(ts[-1])
        s = {
            "clip_id": row["clip_id"],
            "requested_t0_us": t,
            "t0_us": t,
            "image_frames": torch.from_numpy(images).permute(0, 3, 1, 2).unsqueeze(1),
            "camera_indices": torch.ones(5, dtype=torch.long),
            "absolute_timestamps": ts,
            "relative_timestamps": (ts - t).float() / 1e6,
            "camera_pixel_bounds": self.bounds,
        }
        for key in ("xyz", "rot"):
            x = torch.tensor(row[key], dtype=torch.float32)
            s["ego_history_" + key] = x[:20].unsqueeze(0)
            s["ego_future_" + key] = x[20:].unsqueeze(0)
        s["tokenized_data"] = self.pre(data=s)
        return s
