# Metamorphosis Spline Lab

This playground can either integrate editable shooting fields or optimize them
directly from source and target images. It supports classic endpoint
registration and 2D spline regression against timed observations.

Run it from the repository root:

```bash
.venv/bin/python -m draft.playground.splines m0t m1c \
  --steps 16 --control-steps 4 8 12
```

The default device is `auto`, which selects CUDA when available and CPU
otherwise. Use `--device cpu` or `--device cuda` to override it, `--run` to
integrate immediately, `--register` to optimize, or
`--no-show --screenshot spline.png` for a headless
render. Passing `--control-steps` without values creates a spline without jerk
resets. The status line reports progress, the compute device, and image size.

## Inputs

- **Momentum** edits the dual initial momentum `p0`.
- **Acceleration** edits the actual initial acceleration `a0`; each run computes
  the displayed force `u0 = A_I0^-1 a0`.
- **Jerk** edits the initial jerk `r0`.
- **Control jerk** edits the absolute right limit `r(tau_c+)` at the selected mesh
  node. It is not a jerk increment.
- Left-drag paints positive values, right-drag paints negative values, and
  Shift-drag erases. With a trajectory on screen, click anywhere on the source
  image to focus the window. Drag at least five screen pixels to start editing.
- **Clear displayed field** clears only the field named above the source image.
- **Clear all fields** clears every initial and control field while preserving
  the images and parameters.

Press `P` or click **Parameter** for the categorized controls:

- **Model** selects Classic or Spline and contains `rho`, the operator, its
  parameters, the optimized-initial-field checkboxes, and an interactive
  normalized control-time line. Unchecked initial fields remain fixed;
  with a cold start they are zero, while a warm momentum remains at its
  regression value. Control jerks remain optimized. Both models support Sobolev and Gaussian kernels.
  Gaussian width is measured in pixels. Both modes use Demeter’s `GaussianRKHS` with `normalized=False` (unit peak). Spline mode integrates on a padded grid with zero-extended initial momentum.
  The solver extends image intensities by their nearest border value and integrates on a grid
  enlarged by one kernel radius plus one pixel on each side. Observations and displayed
  fields use the original field of view. The Python wrapper accepts the same
  width as `gaussian_sigma=3.0`, or separate widths as `gaussian_sigma=(sigma_y, sigma_x)`.
- **Draw** contains brush size and amplitude. Each
  editable field remembers its own amplitude, shown as `[x...]` in the
  source-panel title;
- **Numerical** contains a Cold/Warm spline initialization choice, the
  registration cost constant, integration `steps`, optimization `iterations`,
  LBFGS learning rate, and the compute-device selector. Cold shows one spline
  parameter column. Warm splits the panel into
  independent Spline and Geodesic Regression columns, each with its own cost,
  steps, iterations, and LBFGS rate. Every observation time must lie on both
  temporal meshes. CUDA is selected by default when available; CPU is always
  available. Registration defaults to 10 optimization iterations and a `1.0`
  learning rate for both models. Rates at or below
  `1e-3` are displayed in scientific notation.

On the control-time line, left-click an empty mesh location to add a control,
drag a marker to move it, and right-click a marker to remove it. A new control
starts with a zero field. Control times are stored as normalized values, so a
control at step 8 of 16 steps moves to step 30 when the resolution changes to
60 steps. Resolutions that would collapse controls onto the same mesh node are
rejected.

The two main actions follow the selected model. **Run** integrates the currently
drawn or loaded fields. **Register** starts from the images using the selected
Cold or Warm initialization, optimizes with temporally preconditioned LBFGS,
then loads the optimized fields and a normal replayed
trajectory into the same editor. Classic uses
one endpoint target. Spline uses every timed target. Warm
initialization first fits a classical geodesic regression with the selected
regression cost, steps, iterations, and LBFGS rate, plus the shared `rho` and
kernel settings, then transfers its momentum with zero
acceleration, jerk, and control fields. The spline stage always uses
source-cometric temporal block coordinates; saved and displayed shooting
fields remain in physical coordinates.

During registration, click **Stop** or press `S` to cancel and return to the previous fields and trajectory.

Press `V` or click **View menu** to open the three-column display. Its source
column reuses the control-time line to select which control jerk field is
displayed, without changing the control topology. That selector
is shown only while **Control jerk** is the selected editable field. The current panel
can show:

- the full metamorphosis image `I(t)`;
- the source transported without photometric change, `I_D(t)`;
- the source modified only by the accumulated photometric source,
  `I_phot(t)`, without advection.

The deformation-only image replays the same semi-Lagrangian transport
as the spline integrator. The photometric-only image starts at the source and
accumulates `dt * residuals_stock[k]` at fixed pixels. Dual `p`, `u`, `r`, and
vector momentum `m` overlays are orange; primal `a = A_I u` and `v = K m`
overlays are yellow. The force is shown as `u = A_I^-1 a`. Press `V` or `Esc`
to close the menu. The source and current columns each have an independent
image switch; hiding an image leaves its field on a black background without
changing any image mode or field selection.

Field squared norms are shown in LaTeX below the source and current images.
The scalar primal field `a` uses `||.||_{I_t}`, while dual fields `p`, `u`, and
`r` use `||.||_{I_t^*}`; no scalar spline field uses a plain L2 norm. The target
panel shows the normalized MSE for whichever full, deformation-only, or
photometric-only image is currently selected. It can also plot global
optimization losses from the last registration. The loss plot skips up to two
initial iterations, keeping at least two points when available. The legend
shows the final full loss, data loss, and weighted regularization cost.

**Next target MSE** and **Closest target MSE** plot the full trajectory’s
pixelwise mean squared error against the next or nearest target in time.
Midpoint ties use the earlier target. After the last target both curves use
that target. Dashed lines mark the source and placed target times.

In **View → Current**, **Spacing (px)** controls the arrow grid. Gaussian
velocity arrows use a uniform grid. **Trajectory scale** (default) fits the
longest sampled arrow across all frames to 1.75 grid intervals. **Per-frame
scale** fits each frame’s longest sampled arrow to the same length. Both
modes hide arrows shorter than 0.1 grid intervals.

The time slider has one value for every state node, including both endpoints.
Orange downward knot markers are clickable; `[` and `]` jump to the previous or
next knot. Blue/purple upward markers are image observations; the currently
displayed target is purple. The target panel shows the first observation at or
to the right of the current node, retaining an observation until the slider
moves past it.

## Persistence

Press `I` or click **Images** for model-specific image actions. Classic shows
only **Load source image** and **Load target image**. Spline shows only
the timed **Manage spline images** view directly, without an intermediate menu.
**Add images** adds unplaced rows; click any mesh node to place the selected
image. Node 0 is the source, marked `[S]`. Placing another image at node 0
promotes it to source and moves the previous source into that image's former
slot. Right-click a non-source row to unplace it.

Press `L` or click **Load / Save** for **Load field**, **Load project**, **Save
field**, **Save project**, and **Save video**. Image loading is kept entirely in
the separate Images view.

A timed image directory has this portable form:

```text
series/
  images.csv       # columns: filename,time
  source.png       # the unique row at time 0
  target_001.png   # rows in (0,1]
  target_002.png
```

It can be loaded by the lab, by `--timed-images`, or directly as the `source`
argument of `MetamorphosisSplines`. A saved project extends this format:

```text
project/
  images.csv
  source.png
  target_001.png
  spline_setup.pt   # always present
  trajectory.pt     # present after Run or Register
  optimization.pt   # present only when the trajectory came from Register
```

**Save project** detects those artifacts from the current application state and
writes one atomic directory. **Load project** needs only that directory; it
restores the setup, any computed trajectory, and optimization history when
present. The exact image tensors come from `spline_setup.pt`; PNG files provide
the portable timed-image representation. If `spline_setup.pt` is absent,
**Load project** uses the currently selected parameters and initializes every
shooting field to zero.

**Save video** requires a computed or loaded trajectory and exports an H.264
MP4 of exactly the current panel: the selected full/deformation/photometric
image, image visibility, field overlay, vector spacing, title, and energy
footer. The video lasts four seconds, with a one-second freeze on each endpoint
and the trajectory over the middle two seconds. MP4 export requires `ffmpeg` on
the system `PATH` and fails with a clear error when it is unavailable.

The standalone `Ctrl+S` setup shortcut stores source, all timed targets,
editable fields, model and numerical parameters, and normalized control times
in one `.pt` file; `Ctrl+O` reloads it. Reopen a setup on launch:

```bash
.venv/bin/python -m draft.playground.splines --setup draft/spline_setup.pt
```

**Save field** stores the currently displayed editable field as a `.pt` file.
**Load field** accepts scalar `.pt`, `.pth`, `.npy`, and `.npz` files supported
by `field_playground_core.py` and replaces the currently selected field. Loaded
fields are resized to the source image. The same load operation is available
without a GUI file dialog, for example:

```bash
.venv/bin/python -m draft.playground.splines m0t m1c \
  --field draft/a0.pt --field-kind acceleration
```

Use `--field-kind control --control-index 1` to initialize a specific control
field; control indices are zero-based.

## Files

- `core.py`: validation, setup persistence, legacy force-to-acceleration migration,
  integration, and detached node-aligned trajectory caches.
- `registration.py`: classic/spline optimizer adapters and normal trajectory replay.
- `project_io.py`: atomic project saving, validation, and loading.
- `editor.py`: reusable scalar painting and per-field undo history.
- `app.py`: application state and interaction coordination.
- `images.py`: image discovery and loading.
- `rendering.py`: panel rendering, overlays, and LaTeX diagnostics.
- `video_export.py`: current-panel frame scheduling, capture, and MP4 encoding.
- `styles.py`: shared colors and display metadata.
- `workspace.py`: persistent image panels, sidebar, timeline, and status layout.
- `menus/`: focused parameter, control-time, image, observation-placement,
  overlay, file, and dialog modules.
- `src/demeter/utils/spline_data.py`: public timed image directory codec.
- `main.py`: CLI construction and launch.
