"""CPU-only converter check against comma.ai's example drive."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from prepare import convert

folder = Path(sys.argv[1])
rows = convert(lambda name: (folder / name).read_bytes(), "example")
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "sample.parquet"
    pq.write_table(
        pa.Table.from_pylist(rows), path, row_group_size=1, compression="zstd"
    )
    with pq.ParquetFile(path) as reader:
        assert reader.num_row_groups == len(rows) > 0
        assert reader.read_row_group(0).to_pylist()[0] == rows[0]
x = np.array([r["xyz"] for r in rows])
assert x.shape == (len(rows), 84, 3)
assert np.allclose(x[:, 19], 0)
assert all(
    len(r["frames_jpeg"]) == 5 and np.all(np.diff(r["timestamps_us"]) > 0) for r in rows
)
rot = np.array([r["rot"] for r in rows])
assert np.allclose(rot[:, 19], np.eye(3), atol=1e-5)
assert np.allclose(np.linalg.det(rot), 1, atol=1e-5)
pred = (x[:, 19, :2] - x[:, 14, :2])[:, None, :] * np.arange(1, 65)[None, :, None] / 5
print(
    len(rows),
    "windows. Constant velocity ADE (m)",
    np.linalg.norm(x[:, 20:, :2] - pred, axis=-1).mean(),
)
