"""One-off rename of the paper figures (task 02 of figure_renaming): happy path, clash, already
renamed, neither present, half-renamed pair, unmapped files.

Every test builds its own figures tree under tmp_path; the real figures folder is never touched.
"""

import pytest

import run_17_rename_paper_figures as R
from sanity_d.figures import PAPER_LABELS, paper_name

PAIRS = R._pairs()
OLD = [o for o, _ in PAIRS]
NEW = [n for _, n in PAIRS]
UNMAPPED = ["perturbation/D4_new_rand-S2_xlog-ylog.pdf", "perturbation/D4_new_rand-S2_summary.txt",
            "pearson-full/D1_spearman-full_top10_scale-row.pdf"]


def _write(root, rel):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(f"content of {rel}".encode())


def _snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "figures"
    root.mkdir()
    for rel in UNMAPPED:
        _write(root, rel)
    return root


def test_mapping_gives_two_files_per_label():
    assert len(PAIRS) == 2 * len(PAPER_LABELS)
    assert ("pearson-full/D1_pearson-full_top10_scale-row.pdf",
            "pearson-full/Fig_sanity_rand_1_D1_pearson-full_top10_scale-row.pdf") in PAIRS
    assert ("completeness/pearson-full/C2_rand-S2_pearson-full_ylin_gaplin_caption_notes.txt",
            "completeness/pearson-full/Fig_complet_2_C2_rand-S2_pearson-full_ylin_gaplin_caption_notes.txt") in PAIRS
    for (sub, name) in PAPER_LABELS:
        assert f"{sub}/{paper_name(name, sub)}.pdf" in NEW


def test_happy_path(tree, capsys):
    for rel in OLD:
        _write(tree, rel)
    before = _snapshot(tree)
    assert R.rename_paper_figures(tree) == 0
    after = _snapshot(tree)
    expected = {(dict(PAIRS).get(k, k)): v for k, v in before.items()}
    assert after == expected                     # renamed with unchanged bytes, nothing else changed
    out = capsys.readouterr().out
    assert sum("→" in line for line in out.splitlines()) == 2 * len(PAPER_LABELS)
    for o, n in PAIRS:
        assert f"{o} → {n}" in out


def test_clash_renames_nothing(tree, capsys):
    for rel in OLD:
        _write(tree, rel)
    _write(tree, NEW[3])
    before = _snapshot(tree)
    assert R.rename_paper_figures(tree) != 0
    assert _snapshot(tree) == before
    out = capsys.readouterr().out
    assert f"clash: {OLD[3]} and {NEW[3]} both exist" in out
    assert "→" not in out


def test_already_renamed(tree, capsys):
    for rel in NEW:
        _write(tree, rel)
    before = _snapshot(tree)
    assert R.rename_paper_figures(tree) == 0
    assert _snapshot(tree) == before
    out = capsys.readouterr().out
    for o, n in PAIRS:
        assert f"{o}: not found (already renamed: {n})" in out
    assert "→" not in out


def test_neither_present(tree, capsys):
    before = _snapshot(tree)
    assert R.rename_paper_figures(tree) == 0
    assert _snapshot(tree) == before
    out = capsys.readouterr().out
    for o in OLD:
        assert f"{o}: not found\n" in out


def test_half_renamed_pair(tree, capsys):
    pdf_old, pdf_new = PAIRS[0]
    notes_old, notes_new = PAIRS[1]
    assert pdf_old.endswith(".pdf") and notes_old.endswith("_caption_notes.txt")
    _write(tree, pdf_new)
    _write(tree, notes_old)
    assert R.rename_paper_figures(tree) == 0
    assert (tree / pdf_new).exists() and (tree / notes_new).exists()
    assert not (tree / pdf_old).exists() and not (tree / notes_old).exists()
    out = capsys.readouterr().out
    assert f"{notes_old} → {notes_new}" in out
    assert f"{pdf_old}: not found (already renamed: {pdf_new})" in out


def test_unmapped_untouched(tree):
    for rel in OLD:
        _write(tree, rel)
    before = {k: v for k, v in _snapshot(tree).items() if k in UNMAPPED}
    R.rename_paper_figures(tree)
    after = _snapshot(tree)
    assert {k: after[k] for k in UNMAPPED} == before
