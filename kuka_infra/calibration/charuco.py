"""Generate a ChArUco calibration board as a vector PDF on an exact A4 page.

The pattern is OpenCV's own CharucoBoard.generateImage on a GRID_MM pixel grid, so
square colours, marker bits and marker IDs are exactly what cv2.aruco.CharucoDetector
expects. It is written as filled rectangles in millimetres: no raster, no scaling.
The page is A4, landscape (297 x 210 mm) or with --portrait 210 x 297 mm, the board is
centred, and the PDF asks viewers not to scale when printing. Keep squares-y odd: OpenCV 4.6 changed the
layout of boards with an even row count, so odd boards read the same in every
OpenCV version. Run:
uv run python scripts/make_charuco_board.py --output-dir src/clab/robots/kuka/assets

Output: <name>.pdf and <name>.json (board parameters for the calibration session).
Existing outputs are rejected unless --overwrite.
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import cv2
import numpy as np

A4_LANDSCAPE_MM = (297.0, 210.0)  # ISO 216
PT_PER_MM = 72.0 / 25.4
GRID_MM = 0.5
MIN_MARGIN_MM = 10.0  # stay clear of printer non-printable edges


def board_image(args: argparse.Namespace) -> tuple[cv2.aruco.CharucoBoard, np.ndarray]:
    """OpenCV board pattern, one pixel per GRID_MM; True = black."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dictionary))
    cells = dictionary.markerSize + 2  # bits plus the one-bit black border
    sizes = {
        "square": args.square_mm / GRID_MM,
        "marker cell": args.marker_mm / GRID_MM / cells,
        "marker margin": (args.square_mm - args.marker_mm) / 2 / GRID_MM,
    }
    for label, size in sizes.items():
        if size <= 0 or abs(size - round(size)) > 1e-9:
            raise ValueError(f"{label} is not a whole number of {GRID_MM} mm pixels")
    if args.squares_y % 2 == 0:
        raise ValueError("Use an odd squares-y; even row counts differ across OpenCV versions")
    board = cv2.aruco.CharucoBoard(
        (args.squares_x, args.squares_y), args.square_mm / 1000, args.marker_mm / 1000, dictionary
    )
    square_px = round(sizes["square"])
    image = board.generateImage((args.squares_x * square_px, args.squares_y * square_px), marginSize=0)
    if not np.isin(image, (0, 255)).all():
        raise ValueError("OpenCV board image is not pure black/white")
    return board, image == 0


def rectangles(black: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Merge black pixels into (col, row, width, height) rectangles."""
    done, open_runs = [], {}
    for row in range(black.shape[0] + 1):
        runs = set()
        if row < black.shape[0]:
            edges = np.flatnonzero(np.diff(np.r_[0, black[row].astype(np.int8), 0]))
            runs = set(zip(edges[::2].tolist(), edges[1::2].tolist()))
        for run in list(open_runs):
            if run not in runs:
                start = open_runs.pop(run)
                done.append((run[0], start, run[1] - run[0], row - start))
        for run in runs:
            open_runs.setdefault(run, row)
    return done


def pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_pdf(
    path: Path, page_mm: tuple[float, float], black: np.ndarray, origin_mm: tuple[float, float], lines: list[str],
    title: str,
) -> None:
    left, top = origin_mm[0], origin_mm[1] + black.shape[0] * GRID_MM
    ops = [f"q {PT_PER_MM:.8f} 0 0 {PT_PER_MM:.8f} 0 0 cm 0 g"]
    for col, row, width, height in rectangles(black):
        x, y = left + col * GRID_MM, top - (row + height) * GRID_MM
        ops.append(f"{x:.3f} {y:.3f} {width * GRID_MM:.3f} {height * GRID_MM:.3f} re")
    ops.append("f Q")  # one nonzero fill: no seams between adjacent rectangles
    for i, line in enumerate(lines):
        y_pt = (origin_mm[1] - 5.0 - 3.5 * i) * PT_PER_MM
        ops.append(f"BT /F1 7 Tf {left * PT_PER_MM:.2f} {y_pt:.2f} Td ({pdf_text(line)}) Tj ET")
    stream = zlib.compress("\n".join(ops).encode("ascii"), 9)
    width_pt, height_pt = (side * PT_PER_MM for side in page_mm)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width_pt:.4f} {height_pt:.4f}] "
        "/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".encode("ascii"),
        f"<< /Length {len(stream)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        f"<< /Title ({pdf_text(title)}) /Creator (CLab scripts/make_charuco_board.py) >>".encode("ascii"),
    ]
    out, offsets = bytearray(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    out += b"".join(f"{offset:010d} 00000 n \n".encode("ascii") for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 6 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    path.write_bytes(bytes(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--squares-x", type=int, default=11)
    parser.add_argument("--squares-y", type=int, default=7)
    parser.add_argument("--square-mm", type=float, default=25.0)
    parser.add_argument("--marker-mm", type=float, default=18.0)
    parser.add_argument("--dictionary", default="DICT_4X4_50")
    parser.add_argument("--portrait", action="store_true", help="A4 portrait page (default landscape)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default=None, help="default: charuco_a4_<x>x<y>_<square>mm")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    board, black = board_image(args)
    board_mm = (args.squares_x * args.square_mm, args.squares_y * args.square_mm)
    page_mm = A4_LANDSCAPE_MM[::-1] if args.portrait else A4_LANDSCAPE_MM
    margins = [(page - side) / 2 for page, side in zip(page_mm, board_mm)]
    if min(margins) < MIN_MARGIN_MM:
        raise ValueError(f"Board {board_mm} mm leaves margins {margins} mm on A4; need >= {MIN_MARGIN_MM}")
    ids = board.getIds().ravel()
    name = args.name or f"charuco_a4_{args.squares_x}x{args.squares_y}_{args.square_mm:g}mm"
    pdf_path, json_path = args.output_dir / f"{name}.pdf", args.output_dir / f"{name}.json"
    for path in (pdf_path, json_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite")

    lines = [
        f"ChArUco {args.squares_x} x {args.squares_y} squares | square {args.square_mm:.1f} mm | "
        f"marker {args.marker_mm:.1f} mm | {args.dictionary} | marker ids {ids.min()}-{ids.max()} | "
        f"OpenCV {cv2.__version__} CharucoBoard layout",
        f"A4 210 x 297 mm. Print at 100% / Actual size, no fit-to-page. Check with a ruler: board "
        f"{board_mm[0]:.1f} x {board_mm[1]:.1f} mm. Keep it flat (glue to a rigid board).",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_pdf(pdf_path, page_mm, black, (margins[0], margins[1]), lines, name)
    record = {
        "squares_x": args.squares_x,
        "squares_y": args.squares_y,
        "square_length": args.square_mm / 1000,
        "marker_length": args.marker_mm / 1000,
        "dictionary": args.dictionary,
        "marker_ids": [int(ids.min()), int(ids.max())],
        "legacy_pattern": False,
        "length_unit": "meter",
        "page": f"A4 {'portrait' if args.portrait else 'landscape'} {page_mm[0]:g} x {page_mm[1]:g} mm, board centred",
        "board_size_mm": list(board_mm),
        "generated_with": f"scripts/make_charuco_board.py, OpenCV {cv2.__version__}",
        "note": "Nominal sizes. Measure the print and use the measured square/marker lengths.",
    }
    json_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"{pdf_path}\n{json_path}\nboard {board_mm[0]:.1f} x {board_mm[1]:.1f} mm, margins {margins} mm")


if __name__ == "__main__":
    main()
