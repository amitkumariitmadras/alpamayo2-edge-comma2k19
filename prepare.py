import hashlib
import io
import json
import os
import shutil
import zipfile
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation, Slerp

SOURCE = "commaai/comma2k19"
REV = "4bff77c7254c654c28d4c2726186b4e825adccee"
AXES = np.diag([1.0, -1.0, -1.0])


def convert(read, key):
    t, p, q = [
        np.load(io.BytesIO(read("global_pose/frame_" + k)), allow_pickle=False).astype(
            float
        )
        for k in ("times", "positions", "orientations")
    ]
    t = t.flatten()
    if (
        p.shape != (len(t), 3)
        or q.shape != (len(t), 4)
        or len(t) < 200
        or not all(np.isfinite(x).all() for x in (p, q, t))
        or np.any(np.diff(t) <= 0)
        or np.max(np.diff(t)) > 0.2
        or np.min(np.linalg.norm(q, axis=1)) < 0.9
    ):
        raise ValueError("pose quality")
    r = Rotation.from_quat(q, scalar_first=True)
    # Confirm quaternion direction from moving frames, ignoring near-stationary noise.
    d = np.diff(p, axis=0)
    m = np.linalg.norm(d, axis=1)
    moving = m > 0.15
    if moving.sum() < 100:
        raise ValueError("too little motion")
    scores = [
        np.median(rot[:-1].apply(d)[moving, 0] / m[moving]) for rot in (r, r.inv())
    ]
    if max(scores) < 0.9 or abs(scores[0] - scores[1]) < 0.05:
        raise ValueError("ambiguous orientation")
    world_to_body = r if scores[0] > scores[1] else r.inv()
    interp = Slerp(t, world_to_body.inv())
    jobs = []
    for target in np.arange(t[0] + 2.1, t[-1] - 6.41, 2.0):
        i = t.searchsorted(target)
        ids = (
            t.searchsorted(t[i] + np.array([-2.0, -1.0, -0.5, -0.1, 0]), side="right")
            - 1
        )
        if ids[0] < 0 or t[i] + 6.4 > t[-1]:
            continue
        jobs.append((i, ids))
    need = {j for _, ids in jobs for j in ids}
    images = {}
    with av.open(io.BytesIO(read("video.hevc")), format="hevc") as video:
        count = 0
        for j, frame in enumerate(video.decode(video=0)):
            count += 1
            if j in need:
                buf = io.BytesIO()
                frame.to_image().save(buf, format="JPEG", quality=92)
                images[j] = buf.getvalue()
    if count != len(t):
        raise ValueError("frame count mismatch")
    rows = []
    for i, ids in jobs:
        times = t[i] + np.arange(-19, 65) / 10
        pos = np.stack([np.interp(times, t, x) for x in p.T], axis=1)
        xyz = world_to_body[i].apply(pos - p[i]) @ AXES
        rot = AXES @ (world_to_body[i] * interp(times)).as_matrix() @ AXES
        if np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1)) > 6:
            continue
        rows.append(
            {
                "clip_id": key,
                "timestamps_us": np.rint(t[ids] * 1e6).astype("int64").tolist(),
                "frames_jpeg": [images[j] for j in ids],
                "xyz": xyz.astype("float32").tolist(),
                "rot": rot.astype("float32").tolist(),
            }
        )
    return rows


def main():
    from huggingface_hub import hf_hub_download

    dest = Path(os.environ["RUN"]) / "data"
    if dest.exists():
        raise FileExistsError("Use a fresh RUN or reuse existing prepared data")
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="preparing-", dir=dest.parent))

    limit = int(os.getenv("SEGMENTS", "30"))
    chunks = os.getenv("CHUNKS", "1").split(",")
    if limit < 1:
        raise ValueError("SEGMENTS must be positive")
    routes = {}
    for chunk in chunks:
        path = hf_hub_download(
            SOURCE,
            "raw_data/Chunk_" + str(int(chunk)) + ".zip",
            repo_type="dataset",
            revision=REV,
        )
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            for n in sorted(names):
                if n.endswith("/video.hevc"):
                    prefix = n[:-10]
                    if prefix + "global_pose/frame_times" in names:
                        routes.setdefault(prefix.split("/")[-3], []).append(
                            (path, prefix)
                        )
    order = sorted(routes, key=lambda s: hashlib.sha256(s.encode()).digest())
    if len(order) < 2:
        raise RuntimeError("Need multiple drives. Try CHUNKS=1,2 in a fresh run.")
    cut = max(1, len(order) // 5)
    manifest = {"source": SOURCE, "revision": REV, "chunks": chunks, "files": {}}
    for split, group, total in [
        ("train", order[cut:], limit),
        ("validation", order[:cut], max(1, limit // 4)),
    ]:
        folder = root / split
        folder.mkdir()
        k = 0
        for j in range(max(len(routes[a]) for a in group)):
            for route in group:
                if j >= len(routes[route]):
                    continue
                path, prefix = routes[route][j]
                key = (
                    hashlib.sha256(route.encode()).hexdigest()[:16]
                    + "-"
                    + prefix.split("/")[-2]
                )
                try:
                    with zipfile.ZipFile(path) as z:
                        rows = convert(
                            lambda name, prefix=prefix: z.read(prefix + name), key
                        )
                except (ValueError, KeyError, av.error.FFmpegError) as error:
                    print("Skip", key, error, flush=True)
                    continue
                if not rows:
                    continue
                out = folder / f"{key}.parquet"
                pq.write_table(
                    pa.Table.from_pylist(rows),
                    out,
                    compression="zstd",
                    row_group_size=1,
                )
                manifest["files"][str(out.relative_to(root))] = [
                    len(rows),
                    hashlib.sha256(out.read_bytes()).hexdigest(),
                ]
                k += 1
                print(split, k, key, len(rows), flush=True)
                if k >= total:
                    break
            if k >= total:
                break
        if not k:
            raise RuntimeError("No usable " + split + " segments")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copy(Path(__file__).with_name("LICENSE-comma2k19"), root / "LICENSE")
    root.rename(dest)
    for group in ("train", "validation"):
        print(
            group,
            sum(
                v[0] for k, v in manifest["files"].items() if k.startswith(group + "/")
            ),
            "windows",
        )


if __name__ == "__main__":
    main()
