"""Fig. 3 rebuilt at m = 4 IG steps, in the exact layout of the published figure.

The published Fig. 3 (`figure3_paper_final_temp925-precip_20200827T1200_31.5N93.0W.pdf`)
was rendered by `figure3_builder.ipynb` at commit bce0e83 with IG_STEPS = 16, while the
paper text says 4 steps. This script replays that notebook's settings (config cell 4,
then split-layout cell 6, in that order and literally) through `f3.configure()` and
renders two files with `make_figure_split()`. Four settings the published kernel held but
the notebook never saved are added (see configure_published); with them the m = 16
render is pixel-identical to the published file.

The two renders:

  m16  the published figure re-rendered with today's builder, as a layout proof and as
       the reference ranking. Written to --check-dir, under the published stem
       (`fig_stem("paper_final")`), never into notebooks/.
  m4   the new Fig. 3, written to notebooks/ under `fig_stem("paper_final_m4")`:
       figure3_paper_final_m4_temp925-precip_20200827T1200_31.5N93.0W.{pdf,png}.

For each render it prints the top-10 ranking rows of both targets (the rows the figure
draws) and the wall time. Nothing in figure3_builder.py is changed; every setting goes
through configure(). Runs on CPU (the builder's DEV), so it does not compete for MPS.

Run from the repo root, in the `cute_GNNs` env:

    python notebooks/figure3_paper_m4.py --check-dir <dir> [--only m16|m4]

--check-dir defaults to <system tmp>/figure3_m16_check (tempfile.gettempdir()), outside
the repo. Without --only both renders run, m16 first.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parent
if str(NOTEBOOKS) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import figure3_builder as f3  # noqa: E402

DEFAULT_CHECK_DIR = Path(tempfile.gettempdir()) / "figure3_m16_check"


def configure_published(ig_steps):
    """The settings of figure3_builder.ipynb at bce0e83: cell 4, then cell 6."""
    # cell 4
    f3.configure(
        DATASET="aug2020.zarr",
        PRED_TIME="2020-08-27T12:00:00",
        MODEL="graphcast",
        NODE_LATLON=(31.5, -93.0),
        METHOD="ig",
        IG_STEPS=ig_steps,
        INPUT_STEP="t-6h",
        ATTR_SCALE="max",
        ATTR_PCT=99.0,
        ROWS=[
            dict(target=("temperature", 925), source=("temperature", 925)),
            dict(target=("total_precipitation_6hr", None), source=("total_precipitation_6hr", None)),
        ],
        CROP_CENTER=None,
        CROP_HEIGHT=26.0,
        ZOOM=0.8,
        CROP_ASPECT=1.8,
        ERROR_SCALE="crop",
        SHOW_TOP_SOURCE=False,
        RANK_TOP_N=10,
        RANK_TICK_ROT=90,
        RANK_XMAX=22,
        MAP_W=1.7,
        RANK_W=1,
        ROW_H=1,
    )
    # cell 6
    f3.configure(PANEL_LETTERS=True,
                 PANEL_LETTER_SCOPE="all",
                 PANEL_LETTER_FMT="({})",
                 PANEL_LETTER_START="a",
                 PANEL_LETTER_PAD=(-3, 0))
    f3.configure(LEGEND_FS=6.5, CHIP_FS=6.5)
    f3.configure(V2_RANK_HORIZ=True)
    f3.configure(RANK_XMAX=18)
    f3.configure(CB_H=0.03)
    f3.configure(SAVE_TIGHT=True)
    # Not in the committed notebook: the kernel that rendered the published file held
    # these too (cell 4 ran at execution count 117, the save cell at 126). Recovered by
    # measuring the published PDF; with them the m = 16 render is pixel-identical to it
    # and save() prints the same "canvas 5.65 x 2.41 in, file 5.34 x 2.01 in".
    f3.configure(V2_ROW1_H=0.6,       # maps 1.2 x 0.6 in (default .70)
                 TICKLAB_FS=4.5,      # ranking row labels (split default 5)
                 V2_ROWSPACE=-0.04,   # ranking row 0.0475 in higher (default .0075)
                 SAVE_PAD=0)          # no white border around the tight crop (default .02)


def print_top10(tag):
    """The ranking rows the figure draws, for every target."""
    for cfg in f3.ROWS:
        node, _ = f3.row_node(cfg)
        rows = f3.rank_rows(f3.attribution(*cfg["target"], node=node)["ranking"])
        print(f"top-10 [{tag}] target {f3.key_of(*cfg['target'])}")
        for i, r in enumerate(rows[:10], 1):
            step = "t-6h" if r["t6"] > 0 else "t-12h"
            print(f"  {i:2d}  {r['feature']:<28s} {step:<6s} {r['pct']:7.3f} %")


def render(tag, ig_steps, save_dir, variant):
    configure_published(ig_steps)
    f3.configure(SAVE_DIR=Path(save_dir))
    f3.load()                       # model + data load kept out of the render time
    t0 = time.perf_counter()
    fig = f3.make_figure_split()
    out = f3.save(fig, f3.fig_stem(variant))
    dt = time.perf_counter() - t0
    plt.close(fig)
    print(f"[{tag}] IG_STEPS={ig_steps} wrote {out} in {dt:.1f} s (wall, {f3.DEV})")
    print_top10(tag)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check-dir", type=Path, default=DEFAULT_CHECK_DIR,
                    help=f"where the m = 16 check render goes (default {DEFAULT_CHECK_DIR})")
    ap.add_argument("--only", choices=("m16", "m4"), help="run one render only")
    args = ap.parse_args()

    check_dir = args.check_dir.resolve()
    if check_dir == NOTEBOOKS or NOTEBOOKS in check_dir.parents:
        sys.exit(f"--check-dir must be outside {NOTEBOOKS}")

    if args.only in (None, "m16"):
        check_dir.mkdir(parents=True, exist_ok=True)
        render("m16", 16, check_dir, "paper_final")
    if args.only in (None, "m4"):
        render("m4", 4, NOTEBOOKS, "paper_final_m4")


if __name__ == "__main__":
    main()
