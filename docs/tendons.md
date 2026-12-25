<!-- SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Massless Routed Tendons

```{experimental}
The massless-tendon API (`TendonGuide`, `TendonGuideType`, `TendonGuideFlags`,
`ModelBuilder.add_tendon`, the `Model.tendon_*` and `State.tendon_*` arrays, and the XPBD/VBD
`tendon_*` parameters and diagnostics) may change without a deprecation period.
Native routed-tendon USD authoring and MuJoCo lowering below are design sketches,
not implemented APIs. Existing MuJoCo-provider tendon import is supported separately.
```

Newton's tendon model represents a massless cable routed through guides attached
to rigid bodies or the world. It complements Newton's rod-based cable model: rods discretize
the cable itself into massive bodies, while a tendon stores only its route and
applies forces to the bodies along that route.

The route geometry follows Müller et al., *Cable Joints* (SCA 2018), and the
Newton tendon model supports finite capstan friction at circular rollers and
pinholes. Both {class}`~newton.solvers.SolverXPBD` and
{class}`~newton.solvers.SolverVBD` consume the same tendon model and mutable
routing state. Other built-in solvers do not simulate native tendons.

## Model construction

Pass a complete ordered list of {class}`~newton.TendonGuide` entries to
{meth}`~newton.ModelBuilder.add_tendon`. A guide describes the cable's interaction
with a body or the world; it is not an articulation link. Each guide after the first can specify the initial
`material_length` of its incoming segment. This is the unstretched length of the
tendon material between that guide and the previous one. The model stores these authored values in
`Model.tendon_segment_material_length`; the corresponding state array tracks the material as it moves.

Set the material properties once: `add_tendon(route, compliance=0.01, damping=2.0)`. Tendon compliance is axial
strain per newton (1/EA, in 1/N): 1 N produces 1% strain in this example.
Zero requests an inextensible tendon.
Damping is force per unit strain rate (N·s); a strain rate of 0.5/s adds 1 N
before the tension and body-motion limits. For an inextensible tendon, damping must be zero.
Segment compliance [m/N] equals tendon compliance [1/N] times the segment's current material length [m].
The product of tendon compliance and total available material length must fit in a float32.
For example, at `compliance=0.01` a segment with 0.5 m of material has compliance 0.005 m/N.
The same material law applies on elastic roller arcs.

The builder validates the entire route before changing any tendon arrays.
At least two guides are required, all belonging to the same simulation world.
Use `TendonGuide(body=-1, ...)` for a world-attached anchor, pinhole, or roller.
Its offset and axis are world-space coordinates, and it belongs to the builder's
current world. Body-attached guides retain body-local offsets and axes.
When using `add_world` or `replicate`, author world-attached routes in the source
builder. Adding them afterward does not infer ownership from a copied body's
world: outside a world context, new world-attached guides belong to world `-1`.
Routes are open and must start and end with an `ANCHOR` (the default guide type). Internal anchors are allowed;
they prevent material transfer between their incoming and outgoing spans.

```python
import newton

builder = newton.ModelBuilder()

payload_body = builder.add_body(mass=1.0)

tendon = builder.add_tendon(
    [
        newton.TendonGuide(body=-1, offset=(-1.0, 0.0, 0.0)),
        newton.TendonGuide(
            body=-1,
            guide_type=newton.TendonGuideType.PINHOLE,
            offset=(0.0, 0.0, 1.0),
            mu=0.1,
        ),
        newton.TendonGuide(
            body=payload_body,
            offset=(1.0, 0.0, 0.0),
        ),
    ],
    compliance=1.0e-6,
    damping=0.1,
)

# VBD requires tendon-connected bodies to receive different graph colors.
builder.color()
model = builder.finalize()
```

A negative `material_length` measures the initial segment material length from the
authored body poses. Explicit non-negative values use SI units of metres.
The returned index addresses `model.tendon_start`: a tendon's guides occupy
`[tendon_start[tendon], tendon_start[tendon + 1])` after finalization. Its
segment range starts at `tendon_start[tendon] - tendon` and has one fewer entry
than its guide range.

`add_builder`, `add_world`, and `replicate` copy guide and segment data and remap
body indices. Local offsets and axes follow the copied body transforms;
fixed-joint collapse transforms them into the retained body's frame, or world
space when the body is merged into the world. Placement transforms apply directly
to world-attached guides when composing or replicating builders.

## Guide types

| Type | Behavior |
| --- | --- |
| `ANCHOR` | Fixes the cable to a body-local point. |
| `PINHOLE` | Routes the cable through a body-local point. Material can transfer between the adjacent spans according to the local bend angle and friction coefficient. |
| `ROLLER` | Routes the cable around a circular roller. Tangent points and wrap length are updated from the current body poses. |

For a roller guide, `offset` is the roller center, `axis` is the roller axis,
`radius` is its contact radius, and `orientation` selects the winding side
(`1` or `-1`). The friction coefficient `mu` limits the adjacent tension
ratio using the capstan relation

```text
T_tight / T_slack <= exp(mu * theta)
```

where `theta` is the angle across the contact. On a discretized wrap this bound applies
between neighboring arc pieces at their local angle. The exponent for each
individual bound is capped at 20. A zero coefficient permits free slip.

For a roller, `initial_turns=0` selects the arc from the incoming
to the outgoing tangent in the authored winding direction, from 0 to just
under 360 degrees. Each extra turn adds a circumference: if the tangents are
opposite, `initial_turns=1` starts at 540 degrees. Omitting the option
keeps the original short-arc initialization. As the tendon moves, the solver
tracks the wrap continuously, including when it unwinds through a full turn.
The total angle is stored in float32, so angular resolution decreases as turns accumulate.
For both fixed and dynamic rollers, each tangent point must move less than
180 degrees around the roller in its local frame per substep. At 180 degrees
or more, the starting and ending poses alone do not determine which way it moved.
Spinning the roller under stationary tangent points does not change the wrap.
All turns lie in the same plane and share the same radius.

On an elastic tendon, the material on a roller stretches like the straight segments.
For example, a frictionless roller under uniform end tension has the same strain
along the arc and both straight segments. With friction, one part of the wrap can
stick while another slips. Newton divides the arc into equal angular pieces and
keeps the unstretched length in each. It moves that material with the rotating
surface, then solves for slip across the whole tendon, including its straight segments.

By default, a compliant tendon adapts the number of pieces as the roller winds and
unwinds. Each roller's `wrap_split_ratio` sets the target tension ratio between
neighboring pieces (default `1.65`; any finite value greater than one). At the
start of each substep, the last accepted wrap angle θ (radians) and friction μ set
a target of `1 + ceil(μθ / ln(wrap_split_ratio))` pieces, capped at 32. A smaller
ratio gives finer resolution. A frictionless roller needs one piece. Splits and
merges preserve the unstretched length of the wrap. A loaded arc retains its
existing piece boundaries if merging would erase a stored tension difference.
This can also limit refinement at the 32-piece cap. To fix the resolution, set
`wrap_split_count` and omit `wrap_split_ratio`: a positive count fixes the number
of pieces, and zero selects a rigid arc. An inextensible tendon always has rigid
wraps. Initially, material density on the arc
interpolates between the two adjoining straight segments' densities, capped at
one so that slack in a straight segment does not preload the roller in compression.

Elastic wraps add work to the material solve. On an NVIDIA A40, simulating
4,096 copies of two weights over one roller took 13.9 ms per frame with
adaptive wraps and 9.5 ms with rigid wraps (XPBD sweeps, 16 substeps,
8 iterations, CUDA graph replay). The adaptive solver used three pieces per
roller; fixing the count at three took 12.9 ms. If stretch on the roller is
negligible for your model, set `wrap_split_count=0` on each roller to use
the cheaper rigid-wrap path; the straight segments still stretch.

## Dynamic routing

Setting `dynamic=True` on an internal roller guide lets the solver activate or
bypass that roller from the accepted route geometry at the start of each time
step. `orientation` determines which signed side of the neighboring bypass
span engages the roller. `tendon_activation_tol` on the solver adds a
radius-relative activation gap to prevent state chattering near tangency.

An explicit `initial_turns` starts a dynamic roller engaged. While engaged,
it winds and unwinds like a fixed roller: passing from 370 to 350 degrees
does not release it. Once the last turn unwinds to zero and the bypass is
clear, the tendon detaches. Later contact starts a new wrap, with no turns
carried over.

A candidate can cross zero wrap during a step before the next routing update
bypasses it. A releasing elastic wrap returns its remaining unstretched material to
the bypass; an inextensible wrap returns its signed arc length. A negative angle
is only a transition state for an engaged dynamic roller.

Dynamic routing currently supports isolated rolling candidates only.
Consecutive dynamic roller guides, endpoint candidates, and route reordering
are not supported.

## Solver controls

Both tendon-capable solvers expose these controls:

- `tendon_max_sweeps`: an explicit positive 32-bit limit applies to every material solve.
  The automatic setting (`None`) allows up to 256 sweeps. For elastic wraps with
  early-out enabled, intermediate body iterations use at most eight sweeps; the
  accepted pose and any direct-solver retry keep the full budget.
- `tendon_settle_tol`: relative projected capstan-force residual tolerance for
  stopping sweeps early. Zero disables early-out, including the absolute tolerance.
- `tendon_settle_atol`: absolute projected capstan-force residual tolerance in
  newtons (default `1.0e-6`). Each guide must satisfy
  `error <= atol + tol * max(T_left, T_right)`. Slipping guides must reach
  the appropriate friction boundary; sticking guides must stay inside it.
  At a span's minimum material length, only feasible transfer directions are checked;
  a depleted span cannot supply more material, but it can receive material again.
- `tendon_activation_tol`: radius-relative activation gap for dynamic
  rollers. The default is `2.0e-3`.

The sweep tolerances apply before segment rest lengths are stored as float32.
For a taut segment, a rest-length rounding error changes the reconstructed
elastic tension by the length error divided by compliance. When damping is
within its stroke limits, the tension error also includes the length error
times `damping / dt`. On stiff segments the stored forces can miss the sweep
tolerance even after the projected forces have converged.

XPBD solves tendon stretch and rolling slip as constraint rows. VBD evaluates
the same routed material state as body force and positive-semidefinite local
Hessian contributions. VBD uses a minimum compliance of `1.0e-8 m/N` for straight segments
that act on bodies. Each arc piece uses the same material law as the straight segments.
XPBD does not apply the VBD floor.

Material sweeps first apply the roller's no-slip displacement, then project
the adjacent span tensions into the capstan bounds. Each guide reprojects
its net transfer, allowing later sweeps to undo excessive slip caused by
earlier neighbor updates. A taut cable can stick inside the bounds; an
unloaded cable does not gain grip solely from a high friction coefficient.
Driven rollers therefore need cable loading or pre-tension to transmit
torque. For pre-tension, set incoming-span `material_length` values shorter than
their initial free-span lengths; automatic material lengths (`-1`) do not add
pre-tension.

VBD keeps each roller's local tangent points and capstan ratio fixed during a
body-color sweep and evaluates segment forces at the current trial poses.
It updates the route at the next iteration and at the accepted pose. The final
material update does not move the bodies again, so converged material tensions
alone do not establish that the body reactions have converged.

XPBD applies `joint_linear_relaxation` to tendon stretch corrections.
Rolling slip bounds the accumulated spin reaction and applies its change,
including retraction when tension falls. As with other parallel XPBD
constraints, relaxation may need adjustment for strongly coupled routes.

### Checking for material failures

With either sweeps or direct projection, call `solver.check_tendon_material(state_out)`
after stepping or replaying a CUDA graph. The check synchronizes with the device,
so call it outside graph capture. It raises `RuntimeError` with the world and tendon
indices if material transfer failed at an accepted pose. For example, an expanding
wrap can require more material than the tendon contains.

A failed trial pose can recover before the end of the step. A failure at an accepted
pose stays with the trajectory through later steps and `State.assign()`. Discard
the invalid results, correct the input, and reset the tendon history before retrying.

### Direct material projection (experimental)

Both solvers accept `tendon_material_direct=True` to try a coupled finite-friction
solve of each anchor-separated tendon component.
It supports rolling transport and dynamic circular guides. Sweeps remain the default.
Warp 1.20 or newer avoids zero-initializing the direct solver's scratch arrays on each cold solve.

The ordinary rigid-wrap direct path uses sweeps for inextensible tendons or more
than 32 segments between successive anchors. The elastic-wrap path allocates its
workspace for the expanded route, including the arc pieces on the rollers. On CUDA,
taut pinhole chains of 5–32 segments and expanded elastic-wrap routes of 7–256
segments can use a cooperative stick/slip solve based on
[Kan et al.](https://doi.org/10.1016/j.ymssp.2020.107021). Newton chooses the
path at solver construction: short routes in a large batch can use scalar threads
while longer routes in the same batch use Kan. Both paths solve for
material transfer along the entire route between anchors.
If the direct result fails its numerical or material-length checks, that tendon retries
with sweeps from the same material allocation. Newton checks the tension balance
at each guide after publishing the direct result in float32. This check uses
a relative tolerance of at least eight float32 epsilons (about one part per million) to
account for rounding when tension is recomputed from the stored stretches.
With strong damping and short timesteps, rounding in the damping force can still trigger
a sweep retry at tight tolerances.
Fallback uses `tendon_max_sweeps`, `tendon_settle_tol`,
and `tendon_settle_atol`. Like ordinary sweeps, fallback keeps the material
distribution reached at the sweep limit. Zero relative tolerance disables early-out.
Reconstruct the solver to switch modes. Direct mode does not support differentiation or external rigid-body integration.

An unresolved guide connection between two active spans is rejected rather than
treated as two independent components. In particular, a zero or very short span
at a pinhole can leave its routing direction undefined.

Direct projection also reports invalid guide connections and non-finite material data
through `check_tendon_material()`.

Slack cable can have more than one zero-tension allocation. Direct keeps an
already feasible allocation. If material must move, it minimizes the sum of
squared transfers across the guides: a stretched middle segment between two
equally slack neighbors draws equally from both sides. The resulting segment
material lengths carry over to the next step and are stored as float32.

Select direct mode in Python. USD selection is tracked in
[#5502](https://github.com/newton-physics/newton/issues/5502).

### Observing a tendon

XPBD and VBD report each free segment's transmitted axial tension in newtons at the end of the requested step. Friction can make the actuator-side and link-side tensions different. In XPBD, a hard (zero-compliance) segment with zero effective mass along its direction, such as one between two fixed guides or between anchors or pinholes on the same body, cannot resolve a reaction and reports 0 N even when the cable around it is loaded; read the load from a neighbouring segment with a movable endpoint, which can carry a different tension if the guide between them has friction. For example, to read the link-side tension of a fixed route whose last guide is attached to the link:

```python
k = solver.ObservableKind
obs = solver.observables({k.TENDON_SEGMENT_TENSION})
end = int(model.tendon_segment_start.numpy()[tendon_id + 1])  # once, before stepping
solver.step(state_in, state_out, control, contacts, dt, observables=obs)
link_tension = obs.tendon_segment_tension.numpy()[end - 1]
```

Segment slots for tendon `i` run from `model.tendon_segment_start[i]` up to (excluding) `model.tendon_segment_start[i + 1]`. Request `TENDON_SEGMENT_LENGTH` for the distance between the current attachment points, excluding roller arcs, and `TENDON_SEGMENT_ELONGATION` for that length minus the current material length. Both are in metres; negative elongation means the segment is slack.

With dynamic routing, `state_out.tendon_guide_active` identifies engaged guides. When a roller is bypassed, its two segments become one: the earlier slot reports the merged segment, and the later slot reports zero for all three measurements. Request `TENDON_SEGMENT_ACTIVE` to distinguish a bypassed slot from an active segment carrying zero tension. To sample the link end of such a route, take the last **active** slot in the tendon's range.

Allocate the observables once; pass them only to steps you want to sample. Device kernels can consume the arrays directly; read them with `.numpy()` outside CUDA graph capture. The `tendon_arm` example plots four link-side tensions alongside a pad contact force.

### Tension components (experimental diagnostics)

The solver-owned arrays `tendon_segment_material_tension` and
`tendon_segment_damping_tension` report the constitutive and signed damping
components after a step. For a zero-compliance XPBD segment, the material
component is the tensile constraint impulse divided by the step duration, and
the damping component is zero. For compliant segments, XPBD uses the final
body velocities, including any contact rebound, both to redistribute material
at the guides and to report damping tension.
The instantaneous unilateral axial tension is
`max(material_tension + damping_tension, 0)`. A slack segment transmits no force.
Tendon damping resists changes in positive strain. Pulling one end can
stretch material between two fixed guides as cable slides through them. Identical
taut segments in series through frictionless guides share the elongation rate
equally. Translating cable without stretching it adds no damping.
The solver limits the damping stroke to the lengthening or shortening supplied
by body motion between successive anchors. With the route held still, material
redistribution alone adds no damping.
VBD does not solve XPBD multipliers, so
`tendon_segment_lambda` is zero on the VBD path.

Use the component arrays when debugging the material or damping law. For an
application measuring the force transmitted by a segment, use
`observables.tendon_segment_tension`. The diagnostics
`solver.tendon_segment_active_guide_l/r` identify the current segment endpoints.

## Choosing rods or tendons

Use a massless tendon for a prescribed route through rigid-body guides when
cable inertia, bending stiffness, and free cable contact are negligible. Use
{class}`~newton.Rod` with {meth}`~newton.ModelBuilder.add_rod` when the cable's own
shape and inertia matter, including bending, twisting, sagging, and contact along
its length. A tendon does not exert a bending force while slack or create new
guides when it touches arbitrary geometry. A roller's radius describes its
routing geometry, not the cable thickness.

## Native USD authoring sketch (not implemented)

Keep one stable prim per tendon, for example `/World/Tendons/DriveCable`, so
future actuators and observations can target the tendon itself. Give each guide
its own child prim; this also permits multiple distinct guides on the same body.
An ordered relationship on the tendon prim refers to these guide prims, never
to transient integer body indices. A possible property layout is:

| Owner | Proposed data |
| --- | --- |
| Tendon prim | Ordered `newton:tendon:guides` relationship to guide prims; tendon compliance and damping. |
| Guide prim | `body` relationship; type token `anchor`, `pinhole`, or `roller`; body-local offset and axis. |
| Roller guide | Radius, orientation, friction coefficient, dynamic flag, optional initial wrap count; optional source-geometry relationship. |
| Pinhole guide | Friction coefficient. |
| Guide after the first | Initial material length of the incoming segment, matching `TendonGuide`. |

Lengths and material units need conversion from stage units at import. A geometry
relationship would identify the source shape; it must not silently imply support
for arbitrary collider profiles. Import should resolve body relationships, preserve
authored guide order, and call `add_tendon` once with the complete validated route.
Neither the property names nor a new schema are registered by this implementation.

Newton's MuJoCo provider already imports both fixed and spatial `MjcTendon`
prims into provider-specific `model.mujoco.tendon_*` data. Register
{meth}`~newton.solvers.SolverMuJoCo.register_custom_attributes` before
{meth}`~newton.ModelBuilder.add_usd` to enable this path:

- Fixed tendons use `mjc:path`, optional `mjc:path:indices`, and `mjc:path:coef`
  for weighted joint coordinates.
- Spatial tendons (also the default when `mjc:type` is unauthored) use an ordered,
  optionally indexed path through sites and sphere/cylinder wrapping shapes.
  Pulley branches and wrapping side sites are supported.
- MuJoCo actuator targets referring to tendon prims resolve to those imported
  provider tendons, not to native routed tendons.

See {ref}`MuJoCo tendons in the USD importer <usd-mujoco-tendons>`
for the spatial path attributes. This representation must remain supported. A
future native schema should share compatible tendon identity and authoring
concepts without interpreting joint coefficients as geometric guides or
discarding provider-specific semantics. Importing a MuJoCo tendon does not
create a native `TendonGuide` route for XPBD or VBD.

## MuJoCo compatibility

There is currently **no automatic lowering** between native `Model.tendon_*`
data and `model.mujoco.tendon_*`. Existing MJCF/provider tendons remain a separate
path; choosing `SolverMuJoCo` does not translate a native routed tendon.

The following is a prospective mapping, not a claim of identical solver results:

| Native feature | Potential MuJoCo mapping | Fidelity |
| --- | --- | --- |
| End anchors and frictionless pinholes | Spatial-tendon sites | Exact point geometry. |
| Circular roller in a fixed plane | Cylinder wrapping geom, with side selection | Conditional geometric match; routing conventions need validation. |
| Tendon compliance and damping | Whole-tendon stiffness, damping, and spring length | Approximation; no general one-to-one material-state mapping. |
| Guide capstan friction and rolling material transport | No equivalent in tendon `frictionloss` | Unsupported as an exact mapping. |
| Dynamic routing and activation gap | Optional geom wrapping | Different switching rules; not exact. |
| Internal anchors | Separate tendon paths | Requires splitting the native route. |
| Fixed joint-coordinate tendons or pulley divisors | Existing MuJoCo provider path | Outside this native guide model. |

MuJoCo's spatial routes use sites and sphere/cylinder wrapping geoms; successive
wrapping geoms require intervening sites. Its pulley element branches a path—it
is not a native circular roller. See the [MuJoCo tendon reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#tendon)
and [wrapping overview](https://mujoco.readthedocs.io/en/stable/modeling.html#muscles).
A future converter should start with the compatible frictionless geometry subset
and reject unsupported semantics rather than silently discard them.

## Current limitations

- Tendons are open ordered routes; branching and cyclic routes are not
  represented.
- Roller guides use circular profiles.
- Each arc piece represents its average strain. Resolving a stick/slip boundary
  inside a piece requires finer resolution. When a piece's geometric
  length is at or below the 1 µm material-length floor, the arc shares strain with its two
  adjoining segments until the wrap grows large enough to resolve the pieces again.
- Free-span material lengths are limited to at least `1.0e-6 m` during material
  transfer and dynamic-route transitions. On a route with only rigid wraps, material sweeps
  can add material to enforce this floor. If the amount exceeds float32 roundoff at the accepted
  pose, XPBD and VBD emit an `ERROR`
  diagnostic identifying the tendon and added length. This can happen when
  growing wrapped arcs exhaust the available material, or material transfers
  have not converged. The diagnostic also runs during CUDA graph replay, without
  host synchronization. It does not stop the simulation or repair the material
  budget; reported material lengths and tensions are invalid after this error.
  For elastic wraps, both material methods retain the previous material distribution and
  latch a failure if the new route would require additional material. In either material mode,
  `solver.check_tendon_material(state)` raises `RuntimeError` with status
  `BOUND_INCOMPATIBLE` for the affected world and tendon.
- Fixed roller wraps must remain nonnegative. Crossing below zero emits a
  diagnostic from the accepted pose. A dynamic roller may cross zero before its
  next routing update; a negative wrap that stays engaged after that update is reported.
- Dynamic candidates cannot change their authored order or attach between
  non-neighboring guides.
- Circular neighbors with parallel axes use an exact common tangent, including
  when their centers are axially offset. Overlapping circles
  can have a valid external tangent; an internal tangent requires their center
  distance projected into the roller plane to exceed the sum of their radii.
  With `initial_turns=None`, a dynamic guide with a missing or collapsed initial bypass starts inactive.
  Later undefined bypasses preserve its previous active state. Tilted-axis bypass
  tangents use an iterative solve; if it does not converge within the geometric and float32
  precision tolerance, routing emits a diagnostic, keeps the previous active
  state, and retries at the next substep. An impossible accepted roller span
  emits a diagnostic; preserving its previous attachment points does not make
  that geometry physically valid.
- Native tendon data is not imported from USD/MuJoCo.
- Tendon actuation is not part of {class}`~newton.Control`, and tendon
  diagnostics are solver-owned rather than part of {class}`~newton.State`.
- The tendon path is not differentiable.

## State and runtime updates

Tendons use native attribute domains `TENDON`, `TENDON_GUIDE`, and
`TENDON_SEGMENT` (one fewer segment than guides per route). `add_tendon()` accepts
`label` and route-level `custom_attributes`. Each `TendonGuide` accepts guide-level
`custom_attributes` and incoming-span `segment_custom_attributes`. Declare these
attributes with the corresponding frequency before authoring routes. Integer
custom references may target `tendon`, `tendon_guide`, or `tendon_segment`, as well
as existing domains such as `body`. Builder merging/replication preserves the
domains and remaps references; label prefixes apply to tendon names too.

Tendon routes currently cannot be partitioned by `SolverCoupled` or compacted
into partial `ModelView`s. These operations reject tendon-bearing models rather
than exposing unremapped references. Use a complete model with XPBD or VBD.

Persistent tendon history belongs to {class}`~newton.State`: material length
distribution (including the material on each elastic roller), active guides,
body-local attachment points, and the accumulated
wrap angle of each roller (`tendon_guide_wrap_angle`, in radians). Copying
a state with `State.assign()` copies this history too. The first solver step
initializes a new state's tendon history from the authored route. Solver-owned
tensions, multipliers, and temporary routing arrays are diagnostics/workspace,
not the source of a trajectory's material state.

`solver.reset(state, world_mask=...)` restores the selected worlds' initial
material distribution and rebaselines attachment history at the supplied pose.
It is an initialization operation, not a checkpoint restore: use `State.assign()`
to restore saved tendon history. When reusing VBD after a trajectory discontinuity,
clear its non-tendon solver history first with `solver.reset(state, flags=0)`, then
call `state.assign(checkpoint)` to restore the checkpoint, including tendon history.

After editing `Model.tendon_compliance`, `Model.tendon_damping`, or guide friction, call
`solver.notify_model_changed(ModelFlags.TENDON_PROPERTIES)`. These edits preserve
existing material history. If a roller has elastic arc pieces, switching its tendon between zero and
positive compliance changes how material is represented. Reconstruct the solver and start from a
fresh state or reset all worlds when making that switch. Changing `Model.tendon_segment_material_length` updates
the authored reset baseline: notify the solver, then reset a trajectory to apply
the new lengths. Initialized states keep their existing material distribution
until reset. This is not a tendon actuation interface. Negative
authored material lengths are remeasured from the model's initial pose. Notifications
must run outside CUDA graph capture; in-place edits and resets preserve the buffer
addresses used by captured steps. Replacing model arrays requires recapturing graphs.
Changing route topology or guide geometry requires rebuilding the model and solver.

## References

- Müller, M., Chentanez, N., Jeschke, S., and Macklin, M. [*Cable
  Joints*](https://doi.org/10.1111/cgf.13507). Computer Graphics Forum 37(8),
  2018.
