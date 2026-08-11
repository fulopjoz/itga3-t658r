# Figure 1: WT ITGA3 alpha3-beta1 ectodomain.
# Input: data/trajectories/md_apo_wt_ecto_dry.pdb.
# Chains A and B are alpha3 (1-991) and beta1 (1-728). Seven metals are in
# chains C-I. The genu is orange and residue 658 is a single dark marker.
# The structure and two marker passes use the same camera. assemble_system.py
# reads the marker centroids to place labels. Run from the repository root:
#   pymol -cq src/itga3/figures/pymol/fig1_system_cv.pml

reinitialize
load data/trajectories/md_apo_wt_ecto_dry.pdb, sys

# ---- global look (no inline comments on `set` lines) ------------------------
bg_color white
set ray_opaque_background, 1
set ray_shadows, 1
set ray_shadow_decay_factor, 0.2
set ray_trace_mode, 0
set antialias, 2
set cartoon_fancy_helices, 1
set cartoon_transparency, 0.0
set cartoon_loop_radius, 0.30
set spec_reflect, 0.15
set specular, 0.25
set ambient, 0.36
set direct, 0.60
set depth_cue, 0
set orthoscopic, 1
set field_of_view, 20

# ---- show protein as cartoon, hide everything else first --------------------
hide everything
show cartoon, polymer
set cartoon_side_chain_helper, 1

# selections -- alpha3 = chain A (the larger chain), beta1 = chain B ----------
select a3,   chain A and polymer
select b1,   chain B and polymer
select genu, chain A and resi 600-625

# ---- THREE-COLOUR scheme ----------------------------------------------------
color grey80,    a3
color lightblue, b1
color orange,    genu

# ---- T658R site: ONE small dark sphere (single marker, not a domain colour) -
select res658, chain A and resi 658
show spheres, res658
color grey20, res658
set sphere_scale, 0.55, res658

# ---- orientation (canonical bent-integrin side profile) ---------------------
python
from pymol import cmd

# Orient the bent dimer in a side profile and keep the full ectodomain in frame.
cmd.orient("a3 or b1")
cmd.turn("z", 90)
cmd.turn("y", 12)
cmd.turn("x", 6)
# Use a small negative zoom buffer and shift the view to balance the margins.
# assemble_system.py checks the rendered bounding box for clipping.
cmd.zoom("a3 or b1", -12, complete=1)
cmd.translate([0.0, 22.0, 0.0], camera=1)        # screen-up: balance margins

# remember this exact view so the markers pass uses the identical camera
_VIEW = cmd.get_view()
python end

# ---- PASS 1: the real structure panel ---------------------------------------
ray 2000, 2600
png output/pymol-panels/_fig1_ribbon.png, dpi=300

# ---- marker passes at the same camera ---------------------------------------
# Render each marker alone so the centroid is unambiguous.
python
from pymol import cmd

cmd.set_color("anchor_col", [1.0, 0.0, 1.0])    # pure magenta marker

cmd.pseudoatom("mk_genu", selection="chain A and resi 600-625 and name CA",
               vdw=4.0)
cmd.pseudoatom("mk_658",  selection="chain A and resi 658 and name CA",
               vdw=4.0)

# flat shading so the marker colour is pure -> exact centroid detection
cmd.set("ray_shadows", 0)
cmd.set("ambient", 1.0)
cmd.set("direct", 0.0)
cmd.set("specular", 0.0)
cmd.set("spec_reflect", 0.0)
cmd.color("anchor_col", "mk_genu or mk_658")
cmd.set("sphere_scale", 1.0, "mk_genu or mk_658")

for name, png in [("mk_genu", "_fig1_mk_genu.png"),
                  ("mk_658",  "_fig1_mk_658.png")]:
    cmd.hide("everything")
    cmd.show("spheres", name)
    cmd.set_view(_VIEW)                          # identical camera every pass
    cmd.ray(2000, 2600)
    cmd.png("output/pymol-panels/" + png, dpi=300)
print("[fig1] structure + 2 single-marker anchor renders done (same camera).")
python end
