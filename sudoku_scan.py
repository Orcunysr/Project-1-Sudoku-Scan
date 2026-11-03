"""SudokuScan command-line entry point.

    python sudoku_scan.py --input photo.jpg --outdir out/
    python sudoku_scan.py --batch images_dir/ --outdir results/
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

from sudokuscan import io_utils
from sudokuscan.pipeline import run_pipeline


def process_image(path, outdir, verbose=False):
    """Run the full pipeline on one image and write every output file.

    Never raises: any failure is written as a "not_found" result so that
    one bad image cannot stop a batch run.
    """
    path = Path(path)
    name = path.stem
    t0 = time.perf_counter()
    result = io_utils.new_result(path.name)
    try:
        result = run_pipeline(path, outdir, name, result)
    except Exception as exc:  # keep going, record what went wrong
        result["verdict"] = "not_found"
        result["error"] = f"{type(exc).__name__}: {exc}"
        if verbose:
            traceback.print_exc()
    result["runtime_s"] = round(time.perf_counter() - t0, 3)

    io_utils.write_grid_txt(outdir / f"{name}_grid.txt", result["grid"])
    io_utils.write_result_json(outdir / f"{name}_result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read a sudoku puzzle from a photograph.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="a single image file")
    src.add_argument("--batch", help="a directory of images (grader mode)")
    parser.add_argument("--outdir", required=True, help="output directory")
    parser.add_argument("-v", "--verbose", action="store_true", help="print tracebacks")
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    images = [Path(args.input)] if args.input else io_utils.list_images(args.batch)
    if not images:
        print("no images found", file=sys.stderr)
        return 1

    for path in images:
        r = process_image(path, outdir, verbose=args.verbose)
        extra = f"  ({r['error']})" if "error" in r else ""
        print(f"{path.name}: {r['verdict']}  {r['runtime_s']:.2f}s{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
