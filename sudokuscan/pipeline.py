"""Wires the stages together for one image."""
from sudokuscan import io_utils


def run_pipeline(path, outdir, name, result):
    """Run all stages on one image, writing debug images to outdir.

    Returns the filled-in result dictionary. Stages are added step by step.
    """
    img = io_utils.read_image(path)
    return result
