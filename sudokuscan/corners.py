"""Stage 2b: automatic selection of the four outer puzzle corners.

TO BE WRITTEN BY THE STUDENT. The assignment (Section 11) requires the
corner-selection logic to be written without AI tools.

Contract:
    select_corners(candidates, responses, pre) -> np.ndarray of shape (4, 2)
        candidates : (N, 2) Harris candidate points (x, y), working coordinates
        responses  : (N,) Harris response of each candidate
        pre        : sudokuscan.preprocess.Preprocessed (gray, norm, binary, ...)
    Return the corners in the order TL, TR, BR, BL, in working coordinates,
    chosen from `candidates` (they must come from Harris). Return None if no
    puzzle is found.
"""


def select_corners(candidates, responses, pre):
    return None
