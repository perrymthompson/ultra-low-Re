"""Convert one traced SVG outline into a Selig-format .dat file and check it.

Standalone one-off helper (needs NumPy and matplotlib): run "python selig_svg.py".
For a new shape change d_str, dat_filename, the .dat title, the 7.5% target line
and the .png name. Outputs are overwritten and are not added to the ZIP.
"""
import numpy as np
import matplotlib.pyplot as plt
import zipfile, os

# STEP 1: the input.
# "d" attribute of the traced outline (SVG units, y pointing down).
# Only one relative path is supported: a leading "m", coordinate pairs, and an
# optional closing "z". Curve or other commands will fail.
d_str = (
    "m 126.05018,132.12268 11.40893,0.092 7.82063,0.36803 9.10873,0.64405 7.54461,1.10409 8.37268,1.84015 6.62454,1.93216 5.79646,2.4842 4.41636,2.20818 4.23234,3.03624 0.92008,0.92008 -3.95632,1.65613 -4.32435,0.64405 -5.06041,0.18402 -5.70446,-0.64405 -12.42101,-1.84015 -7.72862,-1.10409 -11.40892,-0.46004 -10.48885,-0.18401 -12.421,0.18401 -10.48885,-0.092 -10.396841,-0.18401 -12.513011,-0.55205 -11.224905,-0.64405 -8.832715,-0.27602 -6.624535,-0.18402 -7.912639,0.64406 -8.740706,1.19609 -6.80855,1.38011 -7.912639,2.20818 -3.128254,0.092 -2.392193,-0.73606 -0.828067,-1.10409 0.644052,-2.11617 2.024164,-2.57621 2.576208,-2.76022 4.692379,-2.76022 6.624535,-2.76023 5.704461,-1.47211 8.28067,-1.47212 5.152416,-0.27603 8.280667,-0.092 11.408924,0.46003 12.881041,0.64406 11.776948,0.36803 11.1329,0.18401 z"
)

# STEP 2: split the text into numbers and group them into (x, y) pairs.
tokens = d_str.replace(',', ' ').split()
assert tokens[0] == 'm'
coords = [float(t) for t in tokens[1:] if t.lower() != 'z']
pairs = np.array(coords).reshape(-1, 2)

# Cumulative sum for relative 'm' (subsequent pairs are relative 'l')
pts_svg = np.zeros_like(pairs)
pts_svg[0] = pairs[0]
for i in range(1, len(pairs)):
    pts_svg[i] = pts_svg[i-1] + pairs[i]

# Convert SVG (y down) -> standard Cartesian (y up)
pts_xy = np.column_stack([pts_svg[:, 0], -pts_svg[:, 1]])

# Print start, end, closure gap of raw SVG path before 'z'
print(f"Number of vertices: {len(pts_xy)}")
print(f"Start pt: {pts_xy[0]}, Last pt: {pts_xy[-1]}, diff: {pts_xy[-1] - pts_xy[0]}")

# STEP 3: find the winding direction, leading edge, trailing edge and tilt.
# Check signed area (shoelace) to know winding direction in Cartesian (y up)
x, y = pts_xy[:, 0], pts_xy[:, 1]
signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
print(f"Signed area (Cartesian y-up): {signed_area:.2f} -> {'CCW (Selig order: TE->upper->LE->lower->TE)' if signed_area > 0 else 'CW (REVERSED from Selig!)'}")

# LE and TE are taken as the leftmost and rightmost traced vertices, so the trace
# needs a vertex at each and must have the leading edge on the left.
# Find LE (min x) and TE (max x)
le_idx = np.argmin(pts_xy[:, 0])
te_idx = np.argmax(pts_xy[:, 0])
print(f"LE idx={le_idx}, pt={pts_xy[le_idx]}")
print(f"TE idx={te_idx}, pt={pts_xy[te_idx]}")

# Check if LE-TE line is tilted
le_pt = pts_xy[le_idx]
te_pt = pts_xy[te_idx]
vec = te_pt - le_pt
chord_len = np.linalg.norm(vec)
tilt_rad = np.arctan2(vec[1], vec[0])
print(f"Chord vector: dx={vec[0]:.4f}, dy={vec[1]:.4f}, length={chord_len:.4f}, tilt={np.degrees(tilt_rad):.3f} deg")

# STEP 4: normalize.
# Translate LE to origin, rotate by -tilt_rad so TE is on x-axis at (1, 0), and scale by 1/chord_len
c, s = np.cos(-tilt_rad), np.sin(-tilt_rad)
R = np.array([[c, -s], [s, c]])
pts_aligned = ((pts_xy - le_pt) @ R.T) / chord_len

# Re-check min x / max x after rotation (in case a neighbor is slightly further)
print(f"After LE-TE alignment: x in [{pts_aligned[:,0].min():.6f}, {pts_aligned[:,0].max():.6f}]")
print(f"  LE pt: {pts_aligned[le_idx]}, TE pt: {pts_aligned[te_idx]}")

# STEP 5: put the points into Selig order.
# Ensure CCW winding (Selig format: TE (1,0) -> upper surface -> LE (0,0) -> lower surface -> TE (1,0))
x_a, y_a = pts_aligned[:, 0], pts_aligned[:, 1]
area_a = 0.5 * np.sum(x_a * np.roll(y_a, -1) - np.roll(x_a, -1) * y_a)
if area_a < 0:
    # Reverse to make CCW
    pts_ccw = pts_aligned[::-1]
    te_idx_ccw = np.argmax(pts_ccw[:, 0])
else:
    pts_ccw = pts_aligned
    te_idx_ccw = np.argmax(pts_ccw[:, 0])

# Roll so it starts at TE, then append TE at end to close the loop
selig = np.roll(pts_ccw, -te_idx_ccw, axis=0)
selig = np.vstack([selig, selig[0]])

# STEP 6: check the result. These only print; nothing is rejected.
# Verify upper vs lower
le_pos = np.argmin(selig[:, 0])
upper = selig[:le_pos+1][::-1]  # LE -> TE
lower = selig[le_pos:]          # LE -> TE
print(f"Upper points: {len(upper)}, mean y: {upper[:,1].mean():.5f}")
print(f"Lower points: {len(lower)}, mean y: {lower[:,1].mean():.5f}")

# Check monotonicity of x along upper and lower
print(f"Upper x strictly increasing? {np.all(np.diff(upper[:,0]) > 0)} (min diff: {np.diff(upper[:,0]).min():.6f})")
print(f"Lower x strictly increasing? {np.all(np.diff(lower[:,0]) > 0)} (min diff: {np.diff(lower[:,0]).min():.6f})")

# Compute thickness and camber cleanly
# Both surfaces are interpolated onto the same 201 x stations; thickness is
# their difference and camber their average.
x_grid = np.linspace(0, 1, 201)
# Sort by x just in case of slight LE overhang for interp
u_ord = np.argsort(upper[:, 0])
l_ord = np.argsort(lower[:, 0])
yu = np.interp(x_grid, upper[u_ord, 0], upper[u_ord, 1])
yl = np.interp(x_grid, lower[l_ord, 0], lower[l_ord, 1])
thick = yu - yl
camber = 0.5 * (yu + yl)
print(f"Max thickness t/c: {thick.max()*100:.2f}% at x/c = {x_grid[np.argmax(thick)]:.3f}")
print(f"Max camber y_c/c:  {camber.max()*100:.2f}% at x/c = {x_grid[np.argmax(camber)]:.3f}")

# Also compare with raw (un-rotated, just scaled) to see how much rotation changed it
pts_unrot = (pts_xy - le_pt) / vec[0]
print(f"Unrotated TE y/c: {pts_unrot[te_idx, 1]:.5f}")

# STEP 7: write the output.
# Save the Selig .dat file (title line, then x y pairs)
dat_filename = 'mb_lr2_7_5_trace_selig.dat'
with open(dat_filename, 'w') as f:
    f.write("MB-LR2-7.5 SVG TRACE (SELIG FORMAT)\n")
    for px, py in selig:
        f.write(f"  {px:10.6f}  {py:10.6f}\n")

# Print full .dat so we can verify every single number!
print("\n=== EXACT SELIG .DAT CONTENT ===")
with open(dat_filename) as f:
    print(f.read())

# STEP 8: plot. Top panel is the outline, bottom is thickness and camber.
# Plot comparison: Raw SVG (flipped y) vs Normalized Selig + Thickness/Camber
fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), gridspec_kw={'height_ratios': [1.3, 1.0]})

ax1 = axes[0]
ax1.plot(upper[:, 0], upper[:, 1], 'o-', color='#1f77b4', ms=4, lw=2.0, label='Upper surface (TE → LE in .dat)')
ax1.plot(lower[:, 0], lower[:, 1], 's-', color='#e6550d', ms=4, lw=2.0, label='Lower surface (LE → TE in .dat)')
ax1.axhline(0, color='gray', ls=':', lw=0.9)
ax1.scatter([selig[0,0], selig[le_pos,0]], [selig[0,1], selig[le_pos,1]], color='black', zorder=6, s=45, label='TE (1,0) & LE (0,0)')
# Annotate direction arrows on upper and lower
mid_u = len(upper)//2
mid_l = len(lower)//2
ax1.annotate('', xy=(upper[mid_u-1,0], upper[mid_u-1,1]), xytext=(upper[mid_u+1,0], upper[mid_u+1,1]),
             arrowprops=dict(arrowstyle='->', color='#1f77b4', lw=2.2))
ax1.annotate('', xy=(lower[mid_l+1,0], lower[mid_l+1,1]), xytext=(lower[mid_l-1,0], lower[mid_l-1,1]),
             arrowprops=dict(arrowstyle='->', color='#e6550d', lw=2.2))
ax1.set_aspect('equal')
ax1.set_xlim(-0.04, 1.04)
ax1.set_ylim(-0.07, 0.14)
ax1.set_xlabel('x / c')
ax1.set_ylabel('y / c')
ax1.set_title(f'Corrected Selig .dat from SVG path1 ({len(selig)} pts, max t/c = {thick.max()*100:.2f}%, max camber = {camber.max()*100:.2f}%)')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=8.5, loc='upper right')

ax2 = axes[1]
ax2.plot(x_grid, thick * 100, lw=2.0, color='#2ca02c', label=f'Thickness t/c (max {thick.max()*100:.2f}% @ x/c={x_grid[np.argmax(thick)]:.2f})')
ax2.plot(x_grid, camber * 100, lw=2.0, color='#9467bd', label=f'Camber y_c/c (max {camber.max()*100:.2f}% @ x/c={x_grid[np.argmax(camber)]:.2f})')
ax2.axhline(7.5, color='#2ca02c', ls='--', lw=1.0, alpha=0.6, label='Target 7.5% thickness')
ax2.set_xlim(0, 1)
ax2.set_xlabel('x / c')
ax2.set_ylabel('Percent of chord (%)')
ax2.set_title('Thickness & Camber Distribution (Corrected)')
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=8.5, loc='upper right')

plt.tight_layout()
plt.savefig('mb_lr2_7_5_trace_selig_fixed.png', dpi=150)
print("Saved mb_lr2_7_5_trace_selig_fixed.png")