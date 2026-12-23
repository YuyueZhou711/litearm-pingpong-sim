#!/usr/bin/env python3
"""Make the printable ChArUco board for the top camera's intrinsic calibration (tools/calib_top_intrinsics.py).

ChArUco = chessboard whose white squares carry ArUco markers: every inner corner has an id, so views where the
board is partly outside the image or covered by a hand still count. 7 x 5 squares, DICT_4X4_50, on A4 landscape,
drawn at exactly 300 dpi:

    python tools/make_charuco_board.py

Writes hardware/calibration/charuco_A4.pdf (print at 100 %, NOT "fit to page"), charuco_A4.png and charuco_board.json (board
definition read by the calibration). A 100 mm scale bar is printed under the board to check the print scale; the
real square size is measured with a ruler after printing and given to the calibration (--square-mm).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hardware" / "calibration"
DPI = 300
MM = DPI / 25.4  # pixels per mm
SQUARES = (7, 5)
SQ_PX = 413  # 34.97 mm at 300 dpi (whole pixels: every square exactly the same size)
MARKER_PX = 310  # 26.25 mm (0.75 of a square)
DICT = "DICT_4X4_50"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def board(square_m: float, marker_m: float):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    return cv2.aruco.CharucoBoard(SQUARES, square_m, marker_m, d)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sq_mm, mk_mm = SQ_PX / MM, MARKER_PX / MM
    b = board(sq_mm / 1000.0, mk_mm / 1000.0)
    W, H = SQUARES[0] * SQ_PX, SQUARES[1] * SQ_PX
    img = b.generateImage((W, H), marginSize=0, borderBits=1)

    # check: the detector finds every inner corner in the generated image
    det = cv2.aruco.CharucoDetector(b)
    cc, ids, _, _ = det.detectBoard(cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
    n_inner = (SQUARES[0] - 1) * (SQUARES[1] - 1)
    print(f"self-check: {0 if ids is None else len(ids)} / {n_inner} inner corners found")

    page = Image.new("L", (round(297 * MM), round(210 * MM)), 255)  # A4 landscape, 3508 x 2480
    x0, y0 = (page.width - W) // 2, (page.height - H) // 2
    page.paste(Image.fromarray(img), (x0, y0))
    dr = ImageDraw.Draw(page)
    f_small = ImageFont.truetype(FONT, 38)
    dr.text((x0, y0 - 95), f"ChArUco {SQUARES[0]}x{SQUARES[1]}  {DICT}  square {sq_mm:.2f} mm  marker {mk_mm:.2f} mm   "
                           "print at actual size / 100 % (not \"fit to page\")", fill=0, font=f_small)
    dr.text((x0, y0 - 50), "Glue it to a flat rigid board. Measure one square with a ruler after printing and pass it as --square-mm",
            fill=0, font=f_small)
    # 100 mm scale bar under the board
    ys = y0 + H + 55
    L = round(100 * MM)
    dr.line([(x0, ys), (x0 + L, ys)], fill=0, width=4)
    for k in range(11):
        x = x0 + round(10 * k * MM)
        dr.line([(x, ys - (28 if k % 5 == 0 else 16)), (x, ys)], fill=0, width=3)
    dr.text((x0 - 10, ys + 8), "0", fill=0, font=f_small)
    dr.text((x0 + L - 40, ys + 8), "100 mm", fill=0, font=f_small)
    dr.text((x0 + L + 170, ys - 20), "← this line must measure exactly 100 mm (if not, the print was scaled)", fill=0, font=f_small)
    dr.text((x0 + L + 170, ys + 28), "5 squares across = 5 squares down in length (if not, the print is stretched: reprint)",
            fill=0, font=f_small)

    page.save(OUT / "charuco_A4.pdf", resolution=float(DPI))
    page.save(OUT / "charuco_A4.png", dpi=(DPI, DPI))
    (OUT / "charuco_board.json").write_text(json.dumps(
        {"squares_x": SQUARES[0], "squares_y": SQUARES[1], "dictionary": DICT, "square_mm_nominal": round(sq_mm, 3),
         "marker_mm_nominal": round(mk_mm, 3), "marker_to_square": MARKER_PX / SQ_PX,
         "opencv": cv2.__version__, "note": "measure the printed square and pass it as --square-mm"}, indent=1))
    print(f"board {W / MM:.1f} x {H / MM:.1f} mm, square {sq_mm:.2f} mm, marker {mk_mm:.2f} mm")
    print("written:", OUT / "charuco_A4.pdf", OUT / "charuco_A4.png", OUT / "charuco_board.json")


if __name__ == "__main__":
    main()
