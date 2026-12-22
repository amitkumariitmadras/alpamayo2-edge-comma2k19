"""Record XY outputs from NVIDIA's unchanged scorer for plots."""

import json
import os

from alpamayo2edge_sft import evaluate_hf as ev

score = ev.compute_min_ade


def record(pred_xyz, target_xyz):
    result = score(pred_xyz, target_xyz)
    with open(os.environ["SAVE_XY"], "a") as out:
        out.writelines(
            json.dumps(
                [
                    p.detach().float().cpu().tolist(),
                    t.detach().float().cpu().tolist(),
                ],
                allow_nan=False,
            )
            + "\n"
            for p, t in zip(pred_xyz[:, 0, :, :, :2], target_xyz[:, :, :2], strict=True)
        )
    return result


if __name__ == "__main__":
    ev.compute_min_ade = record
    ev.evaluate()
