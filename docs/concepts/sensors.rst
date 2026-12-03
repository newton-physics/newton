.. SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Sensors
========

Sensors in Newton provide a way to extract measurements and observations from the simulation. They compute derived
quantities that are commonly needed for control, reinforcement learning, robotics applications, and analysis.

Overview
--------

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

Available Sensors
-----------------

Newton provides four sensor types. See the
:doc:`API reference <../api/newton_sensors>` for constructor arguments,
attributes, and usage examples.

* :class:`~newton.sensors.SensorContact` -- contact forces between bodies or shapes, with friction decomposition,
  optional per-counterpart force matrices, and force-weighted contact positions.
* :class:`~newton.sensors.SensorFrameTransform` -- relative transforms of shapes/sites with respect to reference sites.
* :class:`~newton.sensors.SensorIMU` -- linear acceleration and angular velocity at site frames.
* :class:`~newton.sensors.SensorCamera` -- raytraced color, HDR color, depth, forward-depth, normal, albedo, and
  shape-index rendering; one view per camera transform, mapped to worlds via a per-view selector. Deformable
  visual meshes render too; see :ref:`deformable-visual-camera-output`. Installing ``newton[optix]`` enables
  experimental OptiX ray tracing with ``backend="optix"``; build its shapes with
  ``model.bvh_build_shapes(state, backend="optix")`` and refit them with
  ``model.bvh_refit_shapes(state, backend="optix")``.

Camera Rays from USD and Calibration Data
-----------------------------------------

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

``MSAA`` traces every ray for coverage but shades each covered shape, particle,
or deformable-mesh face using the first ray in bundle order that hits it. That
shaded color is reused for the other rays hitting the same surface, so shading
may come from an off-center subpixel ray. Use ``SSAA`` to shade every ray.
The built-in ray helpers put the pixel-center ray first when ``sample_count`` is
at least three, with the remaining rays evenly spaced around it. With two samples,
they use an off-center pair so the sample pattern remains centered on the pixel.

Camera Render Modes
-------------------

``SensorCamera.RenderConfig.render_mode`` selects how color is computed, on either backend:

- ``SensorCamera.RenderMode.RAYTRACE`` (default) shades the first hit with the lights, hard
  shadows and the hemispheric ambient light, for throughput.
- ``SensorCamera.RenderMode.PATH_TRACE`` (experimental) averages Monte Carlo paths with a
  metallic-roughness BRDF, emissive shapes and the ambient sky as an environment light, for
  fidelity.

Depth, normal, shape-index and albedo outputs are the same in both modes. Each mode compiles once,
so a sensor can switch per :meth:`~newton.sensors.SensorCamera.update` call, and the ``path_*``
settings change without recompiling (only turning fog on or off, or going between one and more
samples per pixel, does):

.. code-block:: python

   fast = SensorCamera.RenderConfig()
   fidelity = SensorCamera.RenderConfig(
       render_mode=SensorCamera.RenderMode.PATH_TRACE, path_samples_per_pixel=4,
       path_denoiser=SensorCamera.PathDenoiser.FILTER,
   )
   camera.update(state, camera_transforms, camera_rays, color_image=color, render_config=fidelity)

Path tracing reads per-shape roughness, metallic and emissive color. Call
:meth:`~newton.sensors.SensorCamera.register_custom_attributes` on the builder before importing,
and :meth:`~newton.ModelBuilder.add_usd` fills them from each shape's bound ``UsdPreviewSurface``.

- **Lights:** paths sample the lights and the emissive spheres and boxes of their world directly,
  combined with BSDF sampling by multiple importance sampling.
- ``path_max_indirect`` (default 10) caps the light a bounce adds, trading a little energy for
  no fireflies; 0 disables it.
- ``path_denoiser`` selects a denoiser (see :class:`~newton.sensors.SensorCamera.PathDenoiser`).
  ``FILTER`` keeps the first hit's direct light exact and smooths the rest of the light over
  albedo with an edge-aware filter guided by normals and depth, cheap enough for thousands of
  small views on any device. ``OPTIX`` runs the OptiX AI denoiser, guided by albedo and normals;
  it needs CUDA and the ``newton[optix]`` extra, on either backend.
- ``path_fog_density`` fills the space in front of the camera with fog that scatters light into
  god rays. Light reaching the fog is not attenuated, and rays that hit nothing see no fog.
- With more than one ``path_samples_per_pixel``, each sample traces its own camera ray through the
  pixel, which anti-aliases edges and details smaller than a pixel. A pixel whose samples find
  different surfaces takes twice as many in a second pass, so edges stay smooth at few samples per pixel.

``tone_mapping`` maps radiance into the color output in either mode: ``SensorCamera.ToneMapping.NONE``
(default) clips it at 1, and ``ACES`` rolls highlights off as RTX renderers do by default. HDR color
stays linear.

Solver Observables
------------------

``SensorIMU`` requires ``SolverBase.ObservableKind.BODY_QDD`` and ``SensorContact``
requires ``SolverBase.ObservableKind.CONTACT_F``. ``SensorContact`` uses only the
linear part of each ``CONTACT_F`` wrench (force [N]); the torque part is ignored.
With :class:`~newton.solvers.SolverSteel` sleeping and ``sleep_skip_constraints=True``,
``SensorContact`` keeps reading the last support force of a sleeping body when every
solver step requests ``CONTACT_F`` on the same contacts buffer and each collision pass
matches to the preceding step's recorded contact set (``contact_matching="latest"``, one
pass per solver step); otherwise the force drops to zero until the body wakes. With ``sleep_skip_constraints=False`` the forces of sleeping bodies are
solved and reported directly (see :ref:`steel_sleep_observable`).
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

Both :class:`~newton.solvers.SolverKamino` and
:class:`~newton.solvers.SolverMuJoCo` populate ``body_qdd``. Kamino reports
the discrete step-average center-of-mass acceleration in the world frame;
impact steps therefore include the velocity impulse divided by the step duration.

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
* ``newton.examples.sensors.example_sensor_contact`` -- SensorContact example
* ``newton.examples.sensors.example_sensor_imu`` -- SensorIMU example
* ``newton.examples.sensors.example_sensor_camera`` -- SensorCamera example (run with ``python -m newton.examples sensor_camera``)
