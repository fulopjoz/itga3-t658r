"""Figure 2 inset (RTTP paper final): 2D chemical structures of the Thr -> Arg"""

import os
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D


def project_root():
    return str(Path(__file__).resolve().parents[3])


# Neutral-backbone amino acids; arginine side chain protonated (+1) as at pH 7.
# Backbone N-CA(-COOH) kept so the reader recognises an amino acid; the
# distinguishing side chain is highlighted.
THR_SMILES = "C[C@@H](O)[C@@H](N)C(=O)O"  # threonine
ARG_SMILES = "NC(=O)[C@@H](N)CCCNC(=[NH2+])N"  # arginine (guanidinium +1)


def side_chain_atoms(mol, ca_excludes):
    """Return atom indices of the side chain = everything except the backbone
    N, C-alpha, carboxyl C and its two O. We approximate by excluding the
    backbone atoms found via a simple SMARTS for the alpha-amino-acid core."""
    core = Chem.MolFromSmarts("[NX3][CX4][CX3](=O)[OX1,OX2]")
    backbone = set()
    for match in mol.GetSubstructMatches(core):
        backbone.update(match)
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in backbone]


def draw_one(mol, legend, hl_color):
    AllChem.Compute2DCoords(mol)
    hl = side_chain_atoms(mol, None)
    hl_bonds = []
    for b in mol.GetBonds():
        if b.GetBeginAtomIdx() in hl and b.GetEndAtomIdx() in hl:
            hl_bonds.append(b.GetIdx())
    drawer = rdMolDraw2D.MolDraw2DCairo(620, 620)
    opts = drawer.drawOptions()
    opts.legendFontSize = 26
    opts.bondLineWidth = 3
    opts.minFontSize = 22
    opts.maxFontSize = 30
    opts.padding = 0.12
    opts.legendFraction = 0.12
    atom_cols = {i: hl_color for i in hl}
    bond_cols = {i: hl_color for i in hl_bonds}
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        legend=legend,
        highlightAtoms=hl,
        highlightBonds=hl_bonds,
        highlightAtomColors=atom_cols,
        highlightBondColors=bond_cols,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()  # PNG bytes


def main():
    root = project_root()
    out_dir = os.path.join(root, "output", "pymol-panels")
    os.makedirs(out_dir, exist_ok=True)

    thr = Chem.MolFromSmiles(THR_SMILES)
    arg = Chem.MolFromSmiles(ARG_SMILES)
    assert thr is not None and arg is not None, "SMILES failed to parse"

    # Highlight colours kept consistent with structure panel (c): the side
    # chain that changes is flagged; Arg's introduced +1 is shown in BLUE
    # (= positive, matching the panel-c halo), Thr's neutral -OH in pale grey.
    thr_png = draw_one(thr, "Thr658  (neutral, polar)", (0.82, 0.82, 0.82))
    arg_png = draw_one(arg, "Arg658  (+1, basic)", (0.62, 0.74, 0.95))

    thr_path = os.path.join(out_dir, "_fig2_rdkit_thr.png")
    arg_path = os.path.join(out_dir, "_fig2_rdkit_arg.png")
    with open(thr_path, "wb") as fh:
        fh.write(thr_png)
    with open(arg_path, "wb") as fh:
        fh.write(arg_png)

    # Stitch the two side by side with an arrow between them into one inset PNG.
    from PIL import Image, ImageDraw, ImageFont

    thr_img = Image.open(thr_path).convert("RGBA")
    arg_img = Image.open(arg_path).convert("RGBA")
    h = max(thr_img.height, arg_img.height)
    arrow_w = 150
    total_w = thr_img.width + arrow_w + arg_img.width
    canvas = Image.new("RGBA", (total_w, h), (255, 255, 255, 255))
    canvas.paste(thr_img, (0, (h - thr_img.height) // 2), thr_img)
    canvas.paste(arg_img, (thr_img.width + arrow_w, (h - arg_img.height) // 2), arg_img)

    draw = ImageDraw.Draw(canvas)
    ax = thr_img.width + 18
    ay = h // 2
    bx = thr_img.width + arrow_w - 18
    draw.line([(ax, ay), (bx, ay)], fill=(20, 20, 20, 255), width=8)
    draw.polygon(
        [(bx, ay), (bx - 26, ay - 16), (bx - 26, ay + 16)],
        fill=(20, 20, 20, 255),
    )
    # "T658R" label above the arrow
    try:
        font = ImageFont.truetype("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf", 34)
    except Exception:
        font = ImageFont.load_default()
    label = "T658R"
    tb = draw.textbbox((0, 0), label, font=font)
    tw = tb[2] - tb[0]
    draw.text((ax + (bx - ax - tw) / 2, ay - 52), label, fill=(150, 20, 20, 255), font=font)

    inset_path = os.path.join(out_dir, "_fig2_rdkit_inset.png")
    canvas.convert("RGB").save(inset_path, dpi=(300, 300))

    print("Figure 2 RDKit chemical inset written.")
    print(f"  inset PNG: {inset_path}  ({canvas.width}x{canvas.height})")
    print(f"  Thr panel: {thr_path}")
    print(f"  Arg panel: {arg_path}")
    print(f"  RDKit: {Chem.rdBase.rdkitVersion}")
    print("  Thr658 = small polar uncharged (-OH); Arg658 = +1 guanidinium, bulky.")


if __name__ == "__main__":
    main()
