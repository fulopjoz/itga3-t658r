# Figure 6: RMSF putty on the ITGA3 alpha3-beta1 ectodomain.
# B-factors hold per-residue RMSF or dRMSF. Input PDBs contain 100 states, so
# one state is extracted before rendering. Residue 658 is marked in yellow.
# Run from the project root: pymol -cq src/itga3/figures/pymol/fig6_putty.pml

reinitialize
bg_color white
set ray_shadows, 0
set ray_opaque_background, 1
set antialias, 2
set ray_trace_mode, 0
set cartoon_putty_radius, 0.40
set cartoon_putty_scale_max, 4
set cartoon_putty_scale_min, 0.6
set cartoon_putty_transform, 0
set cartoon_transparency, 0.0
# label styling (rendered with the structure -> stays oriented + non-overlapping)
set label_size, 28
set label_font_id, 7
set label_color, black
set label_outline_color, white
set label_bg_color, white
set label_bg_transparency, 0.25
set label_bg_outline, 1
set label_connector, 1
set label_connector_color, black
set label_connector_width, 2

# Load the multi-state PDBs and extract one state. Hide the metal records.
load output/md/ecto_bfactor_rmsf_apoWT_v2.pdb, apoWT_raw
load output/md/ecto_bfactor_rmsf_apoT_v2.pdb, apoT_raw
load output/md/ecto_bfactor_dRMSF_mutation_v2.pdb, dmut_raw

create apoWT, apoWT_raw, 1, 1
create apoT,  apoT_raw,  1, 1
create dmut,  dmut_raw,  1, 1
delete apoWT_raw
delete apoT_raw
delete dmut_raw

# Superpose apoT and dmut onto apoWT so all panels share a coordinate frame.
align apoT, apoWT
align dmut, apoWT

hide everything

# ---- shared style helper applied per object --------------------------------
# (a) apo wild-type ----------------------------------------------------------
show cartoon, apoWT
cartoon putty, apoWT
spectrum b, blue_white_red, apoWT and name CA, minimum=0, maximum=8
show spheres, apoWT and chain A and resi 658 and name CA
set sphere_scale, 2.0, apoWT and chain A and resi 658 and name CA
color yellow, apoWT and chain A and resi 658 and name CA

# (b) apo T658R --------------------------------------------------------------
show cartoon, apoT
cartoon putty, apoT
spectrum b, blue_white_red, apoT and name CA, minimum=0, maximum=8
show spheres, apoT and chain A and resi 658 and name CA
set sphere_scale, 2.0, apoT and chain A and resi 658 and name CA
color yellow, apoT and chain A and resi 658 and name CA

# (c) dRMSF map --------------------------------------------------------------
show cartoon, dmut
cartoon putty, dmut
spectrum b, blue_white_red, dmut and name CA, minimum=-2.8, maximum=2.8
show spheres, dmut and chain A and resi 658 and name CA
set sphere_scale, 2.0, dmut and chain A and resi 658 and name CA
color yellow, dmut and chain A and resi 658 and name CA

# Label residue 658 outside the cartoon and connect it to the yellow marker.
python
from pymol import cmd
import math

def add_658_label(obj):
    sel = "%s and chain A and resi 658 and name CA" % obj
    ca = cmd.get_atom_coords(sel)
    com = cmd.centerofmass(obj)
    # unit vector COM -> 658, push the text ~22 A further outboard (screen-clear)
    vx, vy, vz = (ca[0]-com[0], ca[1]-com[1], ca[2]-com[2])
    n = math.sqrt(vx*vx+vy*vy+vz*vz) or 1.0
    off = 22.0
    cmd.label(sel, '"658"')
    cmd.set("label_position", (vx/n*off, vy/n*off, vz/n*off), sel)

for o in ("apoWT", "apoT", "dmut"):
    add_658_label(o)
python end

# Orient on apoWT once and reuse the view for all panels.
disable all
enable apoWT
orient apoWT and polymer
zoom apoWT and polymer, 22

python
from pymol import cmd
view = cmd.get_view()   # captured ONCE from orient apoWT -> identical across panels
print("FIG6_VIEW_MATRIX = %s" % str(view))
import os
out = "output/pymol-panels/fig6"
os.makedirs(out, exist_ok=True)

# each panel: enable just that structure (its 658 label lives on the structure),
# reuse the shared view matrix so all three panels are identically oriented.
for name in ("apoWT", "apoT", "dmut"):
    cmd.disable("all")
    cmd.enable(name)
    cmd.set_view(view)
    cmd.ray(2400, 2400)
    cmd.png("%s/panel_%s.png" % (out, name), dpi=300)
    print("WROTE %s/panel_%s.png" % (out, name))
python end
