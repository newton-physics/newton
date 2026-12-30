.. SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Sensors
========

Sensors extract measurements and observations from a running simulation, such as
accelerations, contact forces, relative poses, tactile maps, and camera images.
They compute the quantities commonly needed for control, reinforcement learning,
robotics applications, and analysis.

.. _available-sensors:

Available Sensors
-----------------

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - Sensor
     - What it measures
     - Requirements
   * - :class:`~newton.sensors.SensorIMU`
     - Linear acceleration and angular velocity at sites, like an inertial
       measurement unit.
     - A solver that reports body accelerations: MuJoCo or Kamino.
   * - :class:`~newton.sensors.SensorContact`
     - Contact forces on selected bodies or shapes, optionally split by
       contact partner and into normal and friction components.
     - A solver that reports contact forces: MuJoCo, Kamino, Steel, VBD, or
       XPBD.
   * - :class:`~newton.sensors.SensorFrameTransform`
     - Poses of shapes or sites relative to reference sites, for example an
       end-effector or object pose observation.
     - Any solver.
   * - :class:`~newton.sensors.SensorTactile`
     - Skin deformation per taxel on compliant pads such as robot fingertips.
       Experimental.
     - Hydroelastic shapes with SDFs and zero margin, and a collision pipeline
       with hydroelastic contacts. No solver required.
   * - :class:`~newton.sensors.SensorCamera`
     - Ray-traced color, depth, surface normal, albedo, and shape-index images,
       with one view per camera.
     - Any solver.

See the :doc:`API reference <../api/newton_sensors>` for constructor arguments,
attributes, and usage examples. Runnable examples are listed under
:ref:`sensor-examples`.

Using Sensors
-------------

Most Newton sensors follow a common pattern:

1. **Initialization**: Configure the sensor with the model and specify what to measure
2. **Update**: Call ``sensor.update(state, ...)`` during the simulation loop to compute measurements
3. **Access**: Read results from sensor attributes (typically as Warp arrays)

.. note::

   Solver-dependent sensors expose ``solver_observable_kinds``. Combine these sets,
   allocate :doc:`solver observables <solver_observables>` once, and pass the
   container to the solver and sensor updates.

   ``SensorCamera`` writes results to output arrays passed into ``update()`` rather than storing them as sensor
   attributes.

.. testcode::

   import warp as wp
   import newton
   from newton.sensors import SensorIMU

   # Build the model
   builder = newton.ModelBuilder()
   builder.add_ground_plane()
   body = builder.add_body(xform=wp.transform((0, 0, 1), wp.quat_identity()))
   builder.add_shape_sphere(body, radius=0.1)
   builder.add_site(body, label="imu_0")
   model = builder.finalize()

   # 1. Create sensor and specify what to measure
   imu = SensorIMU(model, sites="imu_*")

   # Create solver and state
   solver = newton.solvers.SolverMuJoCo(model)
   observables = solver.observables(kinds=imu.solver_observable_kinds)
   state = model.state()

   # Simulation loop
   for _ in range(100):
       state.clear_forces()
       solver.step(state, state, None, None, dt=1.0 / 60.0, observables=observables)

       # 2. Compute measurements from the current state
       imu.update(state, observables=observables)

       # 3. Results stored on sensor attributes
       acc = imu.accelerometer.numpy()   # (n_sensors, 3) linear acceleration
       gyro = imu.gyroscope.numpy()      # (n_sensors, 3) angular velocity

   print("accelerometer shape:", acc.shape)
   print("gyroscope shape:", gyro.shape)

.. testoutput::

   accelerometer shape: (1, 3)
   gyroscope shape: (1, 3)

.. _label-matching:

Label Matching
--------------

Several Newton APIs accept **label patterns** to select bodies, shapes, joints, sites, etc. by name. Parameters that
support label matching accept one of the following:

- A **list of integer indices** -- selects directly by index.
- A **single string pattern** -- selects all entries whose label matches the pattern via :func:`fnmatch.fnmatch`
  (supports ``*`` and ``?`` wildcards).
- A **list of string patterns** -- selects all entries whose label matches at least one pattern.
- A **compiled string regular expression** -- selects all entries whose entire label or name matches the expression via
  :meth:`re.Pattern.fullmatch`.

Ordinary strings always use glob syntax. Compile a pattern with :func:`re.compile` to opt into regular-expression
syntax. Callers who want a regular expression to match a substring can add ``.*`` around that substring explicitly.
For :class:`~newton.selection.ArticulationView`, ``pattern`` is matched against full articulation labels. Joint and
link filters are matched against the final path component of each label.

.. code-block:: python

   import re

   # single pattern: all shapes whose label starts with "foot_"
   SensorIMU(model, sites="foot_*")

   # compiled regular expression: full-match an environment and object label
   SensorIMU(model, sites=re.compile(r"/World/envs/env_[0-9]+/imu_(left|right)"))

   # list of patterns: union of two groups
   SensorContact(model, sensing_shapes=["*Plate*", "*Flap*"])

   # list of indices: explicit selection
   SensorFrameTransform(model, shapes=[0, 3, 7], reference_sites=[1])

.. _shape-groups:

Shape Groups
------------

Ray casts and cameras often need only some shapes: a height scanner hits the terrain, and a camera skips
collision proxies. A **shape group** is a named set of shapes that such queries can be limited to. It is
unrelated to :attr:`ModelBuilder.ShapeConfig.collision_group <newton.ModelBuilder.ShapeConfig.collision_group>`,
which decides which shapes collide.

- Assign shapes to groups with :attr:`ModelBuilder.ShapeConfig.groups <newton.ModelBuilder.ShapeConfig.groups>`.
  :meth:`~newton.ModelBuilder.add_mjcf` puts each geom, but not sites, in the group ``"mujoco_group_<g>"`` of
  its MuJoCo ``group`` ``g``; these names are stable.
- Define a group by criteria with :meth:`ModelBuilder.add_shape_group() <newton.ModelBuilder.add_shape_group>`:
  :class:`~newton.ShapeFlags`, :ref:`labels <label-matching>`, other groups, and exclusions. Criteria are
  evaluated when the builder is finalized or added to another builder, so they also cover shapes added after
  the group is defined.

Groups merge by name when builders are combined, and a group defined by criteria also holds the shapes assigned
to it, so ``add_shape_group("mujoco_group_3", ...)`` adds to the imported geoms of group 3. Since MJCF assets may
use the same geom group for different purposes, combine the group with a label selector to take one asset's geoms:

.. code-block:: python

   builder.add_shape_group("robot_a_colliders", groups=["mujoco_group_3"], shapes="*/RobotA/*")

A model may hold any number of groups. The shape BVH holds
the shapes of the queried groups along with those of
:attr:`ModelBuilder.BvhConfig.shape_flags <newton.ModelBuilder.BvhConfig.shape_flags>`, so list the queried
groups in :attr:`ModelBuilder.BvhConfig.shape_groups <newton.ModelBuilder.BvhConfig.shape_groups>`:

.. code-block:: python

   builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(groups=("terrain",)))
   builder.replicate(env, world_count)
   builder.add_shape_group("robot", shapes="*/Robot/*")
   builder.add_shape_group("lidar", flags=newton.ShapeFlags.COLLIDE_SHAPES, exclude_groups=["robot"])
   builder.default_bvh_cfg.shape_groups = ("terrain", "lidar")
   model = builder.finalize()

   newton.intersect_ray(model, ray_origins=..., ray_directions=..., ray_worlds=..., shape_group="terrain")
   scanner = SensorCamera(model, shape_group="lidar")
   camera = SensorCamera(model)  # the shapes of BvhConfig.shape_flags

Groups cannot be added to the BVH by a query: querying a group that is not in it raises an error.

One :class:`~newton.sensors.SensorCamera` can also render different groups in different worlds and, if constructed with
``cameras`` or ``sites``, for each of those. Select them with :meth:`~newton.sensors.SensorCamera.set_shape_group`, or
the group of all views of one call with the ``shape_group`` argument of :meth:`~newton.sensors.SensorCamera.update`:

.. code-block:: python

   cameras = SensorCamera(model, cameras=["*/wrist", "*/head"], width=64, height=64)
   cameras.set_shape_group("terrain", cameras="*/wrist")  # the head cameras keep the sensor's group
   cameras.set_shape_group("lidar", cameras="*/wrist", worlds=[0, 2])  # only in these worlds
   cameras.update(state, depth_image=depth)

   scanner.update(state, transforms, rays, depth_image=depth, shape_group="terrain")

A query of a group traverses the whole BVH and tests only the group's shapes. If they are all global, such as a
terrain, cast rays with ``ray_worlds`` of ``-1`` and ``enable_global_world=False`` to skip the shapes of each world.
A queried group with shapes outside ``shape_flags`` adds them to the BVH, which every query traverses. Queries of
a group allocate nothing and can be captured in CUDA graphs. Shape groups require the Warp backend. A body variant row
(:meth:`ModelBuilder.add_body_variants() <newton.ModelBuilder.add_body_variants>`) is in the groups of all the
variant shapes it can hold, and queries skip it while it holds no shape or, for a group defined with
``flags``, a shape with none of them. This also holds after the group's builder is merged, so groups of the
same name must be defined with the same ``flags``.

Camera Images
-------------

:class:`~newton.sensors.SensorCamera` renders rigid shapes, particles, and
deformable visual meshes (see :ref:`deformable-visual-camera-output`).

Camera image allocation helpers share the ``allocate_image_`` prefix:
``color``, ``color_hdr``, ``depth``, ``depth_forward``, ``normal``, ``albedo``,
and ``shape_index``. These helpers return zero-initialized arrays on the model's
device. For example, use
:meth:`~newton.sensors.SensorCamera.allocate_image_color` for a packed RGBA
buffer.

:class:`~newton.sensors.SensorCamera` renders one view per world-space camera transform passed to
:meth:`~newton.sensors.SensorCamera.update`. The caller owns the camera-space rays and the per-view transforms.
The ray bundle for a standard USD pinhole camera can be built directly with
:meth:`~newton.sensors.SensorCamera.compute_camera_rays_pinhole_usd`, and the matching world-space per-view
transforms with :meth:`~newton.sensors.SensorCamera.compute_camera_transforms_usd` (which converts the USD stage's
up axis to the model's and composes an optional import ``xform``). For lens models without standard USD attributes,
read the attributes you use in your pipeline and pass the numeric values into the matching helper:

.. code-block:: python

   from pxr import Usd

   from newton.sensors import SensorCamera

   stage = Usd.Stage.Open("scene.usda")
   usd_camera = stage.GetPrimAtPath("/World/Camera")

   camera = SensorCamera(model)
   camera.create_default_light()

   # Camera-space rays for one 640x480 pinhole camera, on the model device.
   camera_rays = SensorCamera.compute_camera_rays_pinhole_usd(640, 480, usd_camera, device=model.device)

   # World-space transform per view, read from the USD camera(s).
   camera_transforms = camera.compute_camera_transforms_usd(usd_camera)
   view_count = camera_transforms.shape[0]

   color = camera.allocate_image_color(view_count, 640, 480)

   # update() syncs deformable-mesh points from state by default; refit the
   # shape/particle BVHs first on any frame whose geometry moved.
   camera.update(state, camera_transforms, camera_rays, color_image=color)

For OpenCV-calibrated pinhole cameras, call
:meth:`~newton.sensors.SensorCamera.compute_camera_rays_pinhole_opencv` with the calibrated intrinsics and
radial, tangential, and optional thin-prism coefficients.

For fisheye cameras, extract the calibration values from your chosen USD attributes and call one of
:meth:`~newton.sensors.SensorCamera.compute_camera_rays_fisheye_opencv`,
:meth:`~newton.sensors.SensorCamera.compute_camera_rays_fisheye_ftheta`, or
:meth:`~newton.sensors.SensorCamera.compute_camera_rays_fisheye_kannala_brandt`. Each helper builds a single-camera
``(height, width, sample_count, 2)`` ray bundle. Set ``sample_count`` to generate
subpixel rays and select ``SensorCamera.AntiAliasing.SSAA`` or ``MSAA`` through
``SensorCamera.RenderConfig.anti_aliasing`` to resolve them.

``SSAA`` shades every ray. ``MSAA`` is cheaper: it traces every ray for
coverage but shades each covered surface only once per pixel, for up to four
surfaces per pixel.

Solver Observables
------------------

``SensorIMU`` requires ``SolverBase.ObservableKind.BODY_QDD`` and ``SensorContact``
requires ``SolverBase.ObservableKind.CONTACT_F``. ``SensorContact`` uses only the
linear part of each ``CONTACT_F`` wrench (force [N]); the torque part is ignored.
Each sensor's ``solver_observable_kinds`` property provides its requirements
without mutating the model. Union the sets when both sensors are present.
Pass a contacts buffer to the factory when requesting contact-indexed
observables, and pass each solver step's buffer to the sensor:

.. code-block:: python

   kinds = imu.solver_observable_kinds | contact_sensor.solver_observable_kinds
   observables = solver.observables(kinds=kinds, contacts=contacts)

   solver.step(state_in, state_out, control, contacts, dt, observables=observables)
   imu.update(state_out, observables=observables)
   contact_sensor.update(state_out, contacts, observables=observables)

Contact observables are sized from the supplied contacts' capacities, not the
current number of contacts. See :ref:`solver_observables` for
pipeline setup with native collision backends and graph capture.

For solver-specific behavior, such as how Kamino defines ``body_qdd`` or how
Steel reports contact forces of sleeping bodies, see :ref:`solver_observables`.

Performance Considerations
--------------------------

Sensors are designed to be efficient and GPU-friendly, computing results in
parallel where possible. Create each sensor once during setup and reuse it
every step -- this lets Newton pre-allocate output arrays and avoid per-frame
overhead.

Requested solver observables may add nontrivial cost to the solver step itself.
Request only the kinds consumed by the application and reuse the allocation.

See Also
--------

* :doc:`sites` -- using sites as sensor attachment points and reference frames
* :doc:`../api/newton_sensors` -- full sensor API reference
* :doc:`solver_observables` -- optional arrays produced by solvers

.. _sensor-examples:

Examples
--------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Sensor
     - Command
   * - ``SensorIMU``
     - ``python -m newton.examples sensor_imu``
   * - ``SensorContact``
     - ``python -m newton.examples sensor_contact``
   * - ``SensorTactile``
     - ``python -m newton.examples sensor_tactile``
   * - ``SensorCamera``
     - ``python -m newton.examples sensor_camera``
