import cv2
import numpy as np


def find_conflicts(grid):
    """Cells that break a sudoku rule (same digit twice in a row, column or box)."""
    grid = np.asarray(grid)
    bad = set()
    groups = []
    for i in range(9):
        groups.append([(i, c) for c in range(9)])
        groups.append([(r, i) for r in range(9)])
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            groups.append([(br + r, bc + c) for r in range(3) for c in range(3)])

    for cells in groups:
        seen = {}
        for r, c in cells:
            d = grid[r, c]
            if d == 0:
                continue
            if d in seen:
                bad.add((r, c))
                bad.add(seen[d])
            else:
                seen[d] = (r, c)
    return sorted(bad)


def draw_debug(rect, grid, conflicts, cell=50):
    img = rect.copy()
    for (r, c) in conflicts:
        overlay = img.copy()
        cv2.rectangle(overlay, (c * cell, r * cell), ((c + 1) * cell, (r + 1) * cell), (0, 0, 255), -1)
        img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)

    for i in range(10):
        w = 2 if i % 3 == 0 else 1
        cv2.line(img, (i * cell, 0), (i * cell, 9 * cell), (255, 0, 0), w)
        cv2.line(img, (0, i * cell), (9 * cell, i * cell), (255, 0, 0), w)

    for r in range(9):
        for c in range(9):
            if grid[r][c]:
                cv2.putText(img, str(grid[r][c]), (c * cell + 34, r * cell + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 160, 0), 2)
    return img
