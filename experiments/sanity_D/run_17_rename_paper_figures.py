"""
One-off rename of the existing paper figures to their prefixed names (figure_renaming.md: D9).

For every entry of `figures.PAPER_LABELS`, renames in place, under <figures_dir>/<subdir>/:
  <code name>.pdf                 → <paper_name>.pdf
  <code name>_caption_notes.txt   → <paper_name>_caption_notes.txt
with `paper_name` from `sanity_d.figures`, so the mapping is not repeated here. Renames only:
nothing is re-rendered, copied, deleted or overwritten, and `tables/` is untouched.

Every mapped file is checked before anything is renamed:
  - clash (old and new name both present): nothing is renamed, every clash is listed, exit 1;
  - old missing, new present: reported as `not found (already renamed: <new>)`;
  - old missing, new missing: reported as `not found`.
Missing files exit 0, so a second run changes nothing. Paths are printed relative to the figures
folder, after one header line naming it.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_17_rename_paper_figures.py [--config <yaml>]
"""

import argparse
import sys
from pathlib import Path

from sanity_d.config import DEFAULT_CONFIG_PATH, load_config
from sanity_d.env_setup import REPO_ROOT
from sanity_d.figures import PAPER_LABELS, paper_name

SUFFIXES = (".pdf", "_caption_notes.txt")


def _pairs() -> list[tuple[str, str]]:
    """(old, new) file paths relative to the figures folder, pdf and caption notes separately."""
    out = []
    for sub, name in PAPER_LABELS:
        new = paper_name(name, sub)
        out += [(f"{sub}/{name}{s}", f"{sub}/{new}{s}") for s in SUFFIXES]
    return out


def rename_paper_figures(figures_dir: Path) -> int:
    """Rename every mapped file under `figures_dir`. 0 when nothing clashed, 1 on any clash
    (then nothing is renamed)."""
    figures_dir = Path(figures_dir)
    shown = figures_dir.relative_to(REPO_ROOT) if figures_dir.is_relative_to(REPO_ROOT) else figures_dir
    print(f"[rename] figures folder: {shown}")
    pairs = _pairs()

    clashes = [(o, n) for o, n in pairs if (figures_dir / o).exists() and (figures_dir / n).exists()]
    if clashes:
        for o, n in clashes:
            print(f"clash: {o} and {n} both exist")
        print(f"[rename] {len(clashes)} clash(es): nothing renamed")
        return 1

    renamed = 0
    for o, n in pairs:
        old, new = figures_dir / o, figures_dir / n
        if old.exists():
            old.rename(new)
            renamed += 1
            print(f"{o} → {n}")
        elif new.exists():
            print(f"{o}: not found (already renamed: {n})")
        else:
            print(f"{o}: not found")
    print(f"[rename] renamed {renamed} of {len(pairs)} files")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = ap.parse_args()
    return rename_paper_figures(load_config(args.config).figures_dir)


if __name__ == "__main__":
    sys.exit(main())
