"""Redraw every main and SI figure from the group-level data in figures/data and compare each PNG with its check value
(figures/expected_png_md5.csv: the published PNG, except Figs. 1, 3 and 4, finished by hand after drawing, and Fig. 5,
whose published PNG is the script's SVG exported by Inkscape; see the column note).

    python figures/make_all.py                 # all figures
    python figures/make_all.py fig3 figS4      # some of them

Each figure runs in its own clean Python process (python -I -B).  Outputs: figures/out/<topic>/ (everything the
scripts write) and figures/out/Figure<N>.png; a summary table is written to figures/out/make_all_report.csv.
Exit status 0 only when every requested figure is identical to its check value (Fig. 5 included, compared as a
whole image).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import runner  # noqa: E402


def main(tags):
    tags = tags or list(runner.FIGURES)
    rows = []
    for t in tags:
        r = runner.run(t)
        if not r["ok"]:
            print(r["log"][-2000:])
        rows.append(r)
    out = runner.OUT / "make_all_report.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["figure", "identical", "status", "png", "md5", "expected_md5", "seconds"])
        for r in rows:
            w.writerow([r["figure"], r["ok"], r["status"], r.get("png", ""), r.get("md5", ""), r.get("expected", ""),
                        r.get("seconds", "")])
    n_ok = sum(r["ok"] for r in rows)
    print(f"{n_ok} of {len(rows)} figures identical to the check value; report {out.relative_to(runner.ROOT)}")
    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
