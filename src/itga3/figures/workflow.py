"""Figure 0 - Analytic workflow (clean, flat, monochrome method diagram)."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("ITGA3_ROOT", Path(__file__).resolve().parents[3])).resolve()
OUT_DIR = Path(os.environ.get("ITGA3_FIGDIR", ROOT / "output/figures")).resolve()
STEM = "fig0_workflow"
DPI = 600

TEX = r"""
\documentclass[border=10pt]{standalone}
\usepackage{fontspec}
\setmainfont{DejaVu Sans}
\setsansfont{DejaVu Sans}   % the tikzpicture uses \sffamily; DejaVu carries Greek α β Δ
\usepackage{tikz}
\usetikzlibrary{arrows.meta,calc}
\usepackage{xcolor}

% ---- monochrome palette (no strong colours) ---------------------------------
\definecolor{boxbd}{RGB}{96,100,106}      % thin dark-grey border (ordinary nodes)
\definecolor{boxfill}{RGB}{246,247,248}   % very-light-grey fill (all nodes)
\definecolor{focalbd}{RGB}{34,38,46}      % heavier near-black border (focal + outcome)
\definecolor{arrowgrey}{RGB}{104,108,114} % medium-grey arrows

\begin{document}
\hyphenpenalty=10000 \exhyphenpenalty=10000 \tolerance=2000
\begin{tikzpicture}[font=\sffamily]
  \tikzset{
    box/.style   ={rectangle, rounded corners=3pt, draw=boxbd,   line width=0.8pt,
                   fill=boxfill, align=center, inner sep=6pt, text=black},
    focal/.style ={rectangle, rounded corners=3pt, draw=focalbd, line width=1.7pt,
                   fill=boxfill, align=center, inner sep=6pt, text=black},
    arr/.style   ={draw=arrowgrey, line width=0.9pt,
                   -{Stealth[length=2.6mm,width=2.2mm]}},
    bus/.style   ={draw=arrowgrey, line width=0.9pt},
  }

  % ---- main spine --------------------------------------------------------
  % L1 -- input  (sits at the old phased-calls row so the spine stays compact)
  \node[box, text width=6.2cm, minimum height=0.95cm] (wgs) at (0,14.45)
       {\bfseries Whole-genome sequencing};

  % L2 -- two ITGA3 variants in trans
  \node[box, text width=6.2cm, minimum height=0.9cm] (gene) at (0,12.8)
       {\textit{ITGA3} variants \textit{in trans}};

  % L4 -- focal variant (heavier border = the one subtle accent)
  \node[focal, text width=8.6cm, minimum height=1.4cm] (t658r) at (0,10.9)
       {\bfseries p.Thr658Arg\, (T658R)\\[2pt]
        {\footnotesize\mdseries maternal missense; paternal allele NMD-cleared}};

  % ---- L5 -- three parallel in-silico analyses ---------------------------
  \node[box, text width=3.6cm, minimum height=1.75cm] (foldx) at (-5.0,7.95)
       {\bfseries FoldX\\[2pt]{\footnotesize\mdseries ΔΔG}};
  \node[box, text width=3.6cm, minimum height=1.75cm] (am) at (0,7.95)
       {\bfseries AlphaMissense\\[2pt]{\footnotesize\mdseries pathogenicity}};
  \node[box, text width=3.8cm, minimum height=1.75cm] (md) at (5.0,7.95)
       {\bfseries Multi-replica MD\\[2pt]
        {\footnotesize\mdseries apo α3β1 ectodomain\\ WT vs T658R}};

  % L6 -- variant-spectrum interpretation
  \node[box, text width=8.6cm, minimum height=1.0cm] (interp) at (0,5.35)
       {Variant-spectrum\ \ +\ \ N-glycosylation sequon};

  % L7 -- outcome (heavier border; BLACK text on light fill -- fully legible)
  \node[focal, text width=8.6cm, minimum height=1.35cm] (out) at (0,3.15)
       {\bfseries Bends the α-genu; fold intact\\[2pt]
        {\footnotesize\mdseries a shape change, not a folding defect}};

  % ---- arrows ------------------------------------------------------------
  % spine
  \draw[arr] (wgs.south)  -- (gene.north);
  \draw[arr] (gene.south) -- (t658r.north);
  % fan-out bus (t658r -> three analyses)
  \draw[bus] (t658r.south) -- (0,9.45);
  \draw[bus] (-5.0,9.45) -- (5.0,9.45);
  \draw[arr] (-5.0,9.45) -- (foldx.north);
  \draw[arr] (0,9.45)    -- (am.north);
  \draw[arr] (5.0,9.45)  -- (md.north);
  % fan-in bus (three analyses -> interpretation)
  \draw[bus] (foldx.south) -- (-5.0,6.45);
  \draw[bus] (am.south)    -- (0,6.45);
  \draw[bus] (md.south)    -- (5.0,6.45);
  \draw[bus] (-5.0,6.45) -- (5.0,6.45);
  \draw[arr] (0,6.45) -- (interp.north);
  % to outcome
  \draw[arr] (interp.south) -- (out.north);
\end{tikzpicture}
\end{document}
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fig0_") as td:
        tdp = Path(td)
        tex_path = tdp / f"{STEM}.tex"
        tex_path.write_text(TEX, encoding="utf-8")

        # 1) compile TikZ standalone -> PDF (xelatex for fontspec + unicode Greek)
        for _ in range(2):
            r = subprocess.run(
                ["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"{STEM}.tex"],
                cwd=td,
                capture_output=True,
                text=True,
            )
        if not (tdp / f"{STEM}.pdf").exists():
            print(r.stdout[-3000:])
            raise SystemExit("xelatex failed to produce a PDF")

        # 2) rasterise PDF -> PNG (>=300 DPI)
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(DPI), "-singlefile", f"{STEM}.pdf", STEM],
            cwd=td,
            check=True,
        )

        # 3) copy finals into the configured figure directory
        shutil.copyfile(tdp / f"{STEM}.pdf", OUT_DIR / f"{STEM}.pdf")
        shutil.copyfile(tdp / f"{STEM}.png", OUT_DIR / f"{STEM}.png")

    print(f"wrote {OUT_DIR / (STEM + '.pdf')}")
    print(f"wrote {OUT_DIR / (STEM + '.png')}  ({DPI} DPI)")


if __name__ == "__main__":
    main()
