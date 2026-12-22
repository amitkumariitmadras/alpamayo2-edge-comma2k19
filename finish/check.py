import json
import math
import os
import sys
from pathlib import Path

r = Path(os.environ["RUN"])
d = Path(sys.argv[1])
(p,) = list((d / "inference").rglob("trajectory_summary.json"))
s = json.loads(p.read_text())
if (
    s["status"] != "completed"
    or s["eval_samples"] != 1
    or not math.isfinite(s["eval_min_ade"])
):
    raise ValueError(s)
record = json.loads((d / "published.json").read_text())
record["single_event_minADE_m"] = s["eval_min_ade"]
record["verified"] = (
    "Downloaded file hashes and one offline inference using the pinned recipe"
)
(r / "report/verified.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
