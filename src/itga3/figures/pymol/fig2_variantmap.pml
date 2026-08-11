# Figure 2: ITGA3 alpha3 T658R variant.
# Outputs: location, local-site, and qualitative charge panels. The structure
# is data/foldx/ITGA3_AF_P26006.pdb in UniProt P26006 numbering.
# Run from the repository root with PyMOL on PATH.

# --- global render hygiene (shared by all panels) ---------------------------
bg_color white
set ray_opaque_background, 1
set ray_shadows, 0
set antialias, 2
set ray_trace_fog, 0
set depth_cue, 0
set cartoon_fancy_helices, 1
set cartoon_transparency, 0.0
set specular, 0.15
set surface_quality, 1
set transparency, 0.0
set label_font_id, 7
set label_size, 26
set label_color, black
set label_outline_color, white

set ray_trace_mode, 1
set ray_trace_gain, 0.10

# Define the shared footprint and variant colours.
set_color cd151blue, [0.27, 0.51, 0.71]
set_color sitered,   [0.70, 0.13, 0.13]
set_color neutralgrey, [0.80, 0.80, 0.80]

# =============================================================================
# PANEL (a) - LOCATION:  whole alpha3, CD151 footprint band, 658 marker
# =============================================================================
load data/foldx/ITGA3_AF_P26006.pdb, a3
hide everything, a3
show cartoon, a3
color neutralgrey, a3
set cartoon_highlight_color, grey60, a3

# CD151-association footprint 570-705 as ONE accent band
select cd151_band, a3 and resi 570-705
color cd151blue, cd151_band

# residue 658 is a single red marker at whole-domain scale.
select site658, a3 and resi 658
color sitered, site658
show spheres, site658 and name CA
set sphere_scale, 1.6, site658 and name CA
set sphere_color, sitered, site658 and name CA

# whole domain in view, slight tilt so the calf-1 CD151 band reads to one side
orient a3
turn y, 18
turn x, 6
zoom a3, 6

# The montage legend labels residue 658, so this panel has no on-structure text.
label a3, ""

ray 2200, 2400
png output/pymol-panels/_fig2_a_location.png, dpi=300

# =============================================================================
# PANEL (b) - ZOOM:  658 calf-1 environment + packing neighbours 626/628/660/712
# =============================================================================
# Restyle the same object for a local stick view.
hide everything, a3
label all, ""

# context cartoon (very light) so the zoom is anchored
show cartoon, a3 and resi 600-730
set cartoon_transparency, 0.55, a3
color grey90, a3

# the local site as sticks
select env_neighbors, a3 and resi 626+628+660+712 and not name C+N+O
select site_sticks,   a3 and resi 658 and not (name C+N+O)

show sticks, env_neighbors
show sticks, site_sticks
set stick_radius, 0.18, a3
set stick_radius, 0.30, site_sticks

color grey55, env_neighbors
util.cnc env_neighbors
color sitered, site_sticks
util.cnc site_sticks
# keep the 658 carbon red so the variant residue stays visually distinct
color sitered, site_sticks and elem C

# a CA sphere on 658 to mark the variant residue
show spheres, a3 and resi 658 and name CA
set sphere_scale, 0.28, a3 and resi 658 and name CA
color sitered, a3 and resi 658 and name CA

# frame tightly on the cluster (small buffer so the sticks fill the panel)
orient a3 and resi 626+628+658+660+712
zoom a3 and resi 626+628+658+660+712, 1.5
turn y, 10

# small, non-overlapping labels on terminal side-chain atoms, fanned out via
# screen-space offsets projected into model space (camera basis from get_view).
label a3 and resi 658 and name CA,  "658"
label a3 and resi 626 and name CA,  "626"
label a3 and resi 628 and name CA,  "628"
label a3 and resi 660 and name CA,  "660"
label a3 and resi 712 and name CA,  "712"

set label_size, 24
set label_connector, 1
set label_connector_color, grey40
set label_connector_width, 1.6

python
from pymol import cmd
v = cmd.get_view()
right = (v[0], v[1], v[2])
up    = (v[3], v[4], v[5])
fwd   = (v[6], v[7], v[8])
def so(dx, dy, dz):
    return (dx*right[0] + dy*up[0] + dz*fwd[0],
            dx*right[1] + dy*up[1] + dz*fwd[1],
            dx*right[2] + dy*up[2] + dz*fwd[2])
# fan the five labels into clearly distinct screen directions, each pulled
# toward the viewer (+z) so the glyph floats in front of the sticks
cmd.set("label_position", so( 0.0,  6.5, 5.0), "a3 and resi 658 and name CA")  # up
cmd.set("label_position", so(-7.0,  2.0, 5.0), "a3 and resi 626 and name CA")  # left
cmd.set("label_position", so(-6.0, -5.0, 5.0), "a3 and resi 628 and name CA")  # down-left
cmd.set("label_position", so( 7.0,  2.0, 5.0), "a3 and resi 660 and name CA")  # right
cmd.set("label_position", so( 6.0, -5.0, 5.0), "a3 and resi 712 and name CA")  # down-right
python end

ray 2200, 2000
png output/pymol-panels/_fig2_b_zoom.png, dpi=300

# =============================================================================
# PANEL (c) - CHARGE:  qualitative electrostatic view, WT (Thr658) vs T658R (Arg658)
# =============================================================================
# Render a local qualitative charge cue rather than a Poisson-Boltzmann field.
# The shared camera shows neutral Thr658 and positively charged Arg658.
python
from pymol import cmd, util

OUT = "output/pymol-panels"

# clean slate
cmd.delete("all")
cmd.load("data/foldx/ITGA3_AF_P26006.pdb", "src")

# Local patch = whole residues whose atoms fall within 12 A of residue 658, so
# the view is the LOCAL environment of the variant, not the whole domain.
cmd.select("patch_sel", "byres (src within 12 of (src and resi 658))")

# Two independent copies from the SAME patch selection (copying wt->mut and then
# mutating would trip the mutagenesis-wizard cleanup and delete the object).
cmd.create("wt",  "patch_sel")
cmd.create("mut", "patch_sel")
cmd.delete("src")
cmd.delete("patch_sel")

# Mutate residue 658 Thr -> Arg with the PyMOL mutagenesis wizard. Use a named
# selection for headless execution and apply the lowest-strain rotamer.
cmd.wizard("mutagenesis")
cmd.refresh_wizard()
_w = cmd.get_wizard()
_w.set_mode("ARG")
cmd.select("_mtgt", "mut and resi 658")
_w.do_select("_mtgt")
_w.apply()
cmd.set_wizard()
cmd.delete("_mtgt")
assert "mut" in cmd.get_names("objects"), "mutagenesis deleted 'mut'"
assert cmd.get_model("mut and resi 658 and name CA").atom[0].resn == "ARG", \
    "residue 658 not mutated to ARG"

# Colours: pale grey context, neutral grey carbons, one blue accent = positive.
cmd.set_color("posblue", [0.20, 0.40, 0.85])

# Freeze a single camera centred on residue 658 so the variant side chain
# dominates BOTH sub-views; pull back enough that nothing clips (no black hole).
cmd.hide("everything")
cmd.show("cartoon", "wt")
cmd.orient("wt and resi 658 expand 9")
cmd.zoom("wt and resi 658 expand 9", 3.5)
cmd.turn("y", 12)
shared_view = cmd.get_view()

def render_charge(obj, png, is_mut):
    cmd.hide("everything")
    # pale-grey cartoon context for the local fold
    cmd.show("cartoon", obj)
    cmd.set("cartoon_transparency", 0.6, obj)
    cmd.color("grey85", obj)
    # neighbouring polar/backbone groups it faces -> thin neutral sticks
    cmd.select("_nb", obj + " and resi 626+628+660+712 and not (name C+N+O)")
    cmd.show("sticks", "_nb")
    cmd.set("stick_radius", 0.14, "_nb")
    cmd.color("grey60", "_nb")
    util.cnc("_nb")
    # the variant residue side chain as sticks
    cmd.select("_site", obj + " and resi 658 and not (name C+N)")
    cmd.show("sticks", "_site")
    cmd.set("stick_radius", 0.28, "_site")
    cmd.set("label_size", 24)
    cmd.set("label_color", "black")
    cmd.set("label_outline_color", "white")
    cmd.set("label_connector", 1)
    cmd.set("label_connector_color", "grey40")
    cmd.set("label_connector_width", 1.6)
    if is_mut:
        # Arg658: blue carbons + a translucent BLUE dot-surface "positive" halo
        # over the guanidinium tip (NE/CZ/NH1/NH2) = qualitative +1 cue.
        cmd.color("posblue", "_site and elem C")
        util.cnc("_site and not elem C")
        cmd.select("_guan", obj + " and resi 658 and name NE+CZ+NH1+NH2")
        cmd.create("halo", "_guan")
        cmd.show("surface", "halo")
        cmd.set("surface_color", "posblue", "halo")
        cmd.set("transparency", 0.45, "halo")
        cmd.set("solvent_radius", 2.0, "halo")
        cmd.label(obj + " and resi 658 and name CZ", '"Arg658 (+1)"')
    else:
        # Thr658: neutral grey carbons, no halo (uncharged -OH)
        cmd.color("grey60", "_site and elem C")
        util.cnc("_site and not elem C")
        cmd.label(obj + " and resi 658 and name CB", '"Thr658 (neutral)"')
    # push the single residue label up into clear space above the site
    cmd.set_view(shared_view)
    v = cmd.get_view()
    rgt = (v[0], v[1], v[2]); upv = (v[3], v[4], v[5]); fwd = (v[6], v[7], v[8])
    off = (10.0*rgt[0] + 9.0*upv[0] + 6.0*fwd[0],
           10.0*rgt[1] + 9.0*upv[1] + 6.0*fwd[1],
           10.0*rgt[2] + 9.0*upv[2] + 6.0*fwd[2])
    cmd.set("label_position", off, "_site and name CZ+CB")
    cmd.ray(1900, 1900)
    cmd.png(png, dpi=300)
    cmd.delete("halo")
    cmd.label(obj + " and resi 658", '""')

render_charge("wt",  OUT + "/_fig2_c_wt.png",  is_mut=False)
render_charge("mut", OUT + "/_fig2_c_mut.png", is_mut=True)
python end
