"""Wires the stages together for one image."""
import cv2

from sudokuscan import io_utils
from sudokuscan.corners import select_corners
from sudokuscan.harris import (HarrisParams, draw_harris_debug, harris_candidates,
                               harris_response, refine_subpixel)
from sudokuscan.preprocess import preprocess


def run_pipeline(path, outdir, name, result, harris_params=HarrisParams()):
    """Run all stages on one image, writing debug images to outdir.

    Returns the filled-in result dictionary.
    """
    img = io_utils.read_image(path)

    # Stage 1
    pre = preprocess(img)

    # Stage 2
    R = harris_response(pre.norm, harris_params)
    candidates, responses = harris_candidates(R, harris_params)
    selected = select_corners(candidates, responses, pre)
    if selected is not None:
        selected = refine_subpixel(pre.gray, selected)
    cv2.imwrite(str(outdir / f"{name}_harris.png"),
                draw_harris_debug(R, candidates, selected))
    result["n_candidates"] = int(len(candidates))
    if selected is None:
        return result
    result["corners"] = pre.to_original(selected)

    # Stages 3-6 follow.
    return result
