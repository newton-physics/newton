.. SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Newton Physics Documentation
============================

.. image:: /_static/newton-banner.jpg
   :alt: Newton Physics Engine Banner
   :align: center
   :class: newton-banner

.. raw:: html
    
   <br />

**Newton** is an open-source, GPU-accelerated physics simulation engine for
robotics and simulation research, built on `NVIDIA Warp
<https://github.com/NVIDIA/warp>`__.

Newton is an umbrella project that brings many physics solvers together:
`MuJoCo Warp <https://github.com/google-deepmind/mujoco_warp>`__, Disney
Research's Kamino, Skild AI's Steel, VBD, implicit MPM, Style3D's solver for
cloth and articulated rigid bodies, Featherstone, XPBD, and more. All of them
simulate the same scene description, so you can pick the solver that fits your
problem, switch between solvers that support your scene with little extra setup,
or couple several solvers in one simulation, for example a MuJoCo robot arm
handling a VBD cable or rigid boxes falling into MPM sand.

Around the solvers, Newton provides a modular toolbox of the components you
need to write a high-performance, accurate simulator: common
:class:`~newton.Model`, :class:`~newton.State`, and
:class:`~newton.solvers.SolverBase` abstractions, OpenUSD, MJCF, and URDF
import, a GPU collision pipeline, sensors, inverse kinematics, actuators and
controllers, and interactive viewers. Newton is designed to be extensible: you
can replace or extend any of these components, or plug in your own solver
through the same interfaces.


Key Features
------------

* **Many solvers**: MuJoCo, Kamino, Steel, VBD, Implicit MPM, Style3D,
  Featherstone, XPBD, and Semi-Implicit. See the :doc:`solvers guide
  </solvers/index>` to compare them.
* **Coupled solvers**: Split one simulation step across several solvers that
  exchange forces, poses, and constraints through a shared model. See
  :doc:`Coupled Solvers </concepts/coupling>`.
* **Modular and extensible**: Replace or extend any component, or add your own
  solver through the common :class:`~newton.solvers.SolverBase` interface.
* **GPU-accelerated**: Built on NVIDIA Warp for fast, scalable simulation.
* **Differentiable**: Supports differentiable simulation for machine learning
  and optimization.
* **Rich import**: Load models from OpenUSD, MJCF, and URDF.
* **Open source**: A `Linux Foundation <https://www.linuxfoundation.org/>`__
  project initiated by Disney Research, Google DeepMind, and NVIDIA, and
  community-built and maintained under the Apache-2.0 license.

.. admonition:: Learn More
   :class: tip

   Start with the :doc:`introduction tutorial </tutorials/00_introduction>` for a
   hands-on walkthrough. For a deeper conceptual introduction, see the
   `DeepWiki Newton Physics page <https://deepwiki.com/newton-physics/newton>`__.


.. _guide-core-concepts:

Core Concepts
-------------

.. mermaid::
   :config: {"theme": "forest", "themeVariables": {"lineColor": "#76b900"}}

   flowchart LR
       subgraph Authoring["Model Authoring"]
           direction LR
           P[Python API] --> A[ModelBuilder]

           subgraph Imported["Imported assets"]
               direction TB
               U[URDF]
               M[MJCF]
               S[USD]
           end

           U --> G[Importer]
           M --> G
           S --> G
           G --> A
       end

       B[Model]

       subgraph Loop["Simulation Loop"]
           direction LR
           C[State] --> D[Solver]
           J[Control] --> D
           E[Contacts] --> D
           D --> C2[Updated state]
       end

       subgraph Outputs["Outputs"]
           direction TB
           K[Sensors]
           F[Viewer]
       end

       A -->|builds| B
       B --> C
       B --> J
       B --> E
       C2 --> K
       E --> K
       C2 --> F

- :class:`~newton.ModelBuilder`: The entry point for constructing
  simulation models from primitives or imported assets.
- :class:`~newton.Model`: Encapsulates the physical structure,
  parameters, and configuration of the simulation world, including
  bodies, joints, shapes, and physical properties.
- :class:`~newton.State`: Represents the dynamic state at a given time,
  including positions and velocities that solvers update each step.
- :class:`~newton.Contacts`: Stores the active contact set produced by
  :meth:`CollisionPipeline.collide <newton.CollisionPipeline.collide>`.
- :class:`~newton.Control`: Encodes control inputs such as joint targets
  and forces applied during the simulation loop.
- :doc:`Solver </solvers/index>`: Advances the simulation by
  integrating physics, handling contacts, and enforcing constraints.
  Newton includes many solvers, including MuJoCo, Kamino, Steel, VBD,
  ImplicitMPM, Style3D, Featherstone, XPBD, and SemiImplicit, and
  :doc:`coupled solvers <../concepts/coupling>` combine several of them in
  one simulation.
  Optional :doc:`solver observables <../concepts/solver_observables>` store
  requested diagnostics such as acceleration and contact force separately
  from simulation state.
- :doc:`Sensors <../concepts/sensors>`: Compute observations from
  :class:`~newton.State`, :class:`~newton.Contacts`, sites, and shapes.
  Solver-dependent sensors declare the optional :doc:`solver observables
  <../concepts/solver_observables>` they consume.
- **Importer**: Loads models from external formats via
  :meth:`~newton.ModelBuilder.add_urdf`,
  :meth:`~newton.ModelBuilder.add_mjcf`, and
  :meth:`~newton.ModelBuilder.add_usd`.
- :doc:`Viewers and debugging <visualization>`: Visualize the simulation in
  real time or inspect it offline.

Simulation Loop
---------------

1. Build or import a model with :class:`~newton.ModelBuilder`.
2. Finalize the builder into a :class:`~newton.Model`.
3. Create any sensors and a :class:`~newton.CollisionPipeline`, then
   allocate one or more :class:`~newton.State` objects plus
   :class:`~newton.Control` inputs and :class:`~newton.Contacts`.
4. Call :meth:`CollisionPipeline.collide <newton.CollisionPipeline.collide>` to populate the
   contact set for the current state.
5. Step a :doc:`solver </solvers/index>` using the current
   state, control, and contacts.
6. Update sensors, inspect outputs, render, or export the results.

Quick Links
-----------

- :doc:`installation` — Setup Newton and run a first example in a couple of minutes
- :doc:`tutorials` — Browse the guide's tutorial landing page
- :doc:`Solver guide </solvers/index>` — Compare solver features and find solver-specific guidance
- :doc:`Coupled Solvers </concepts/coupling>` — Combine several solvers in one simulation
- :doc:`Introduction tutorial </tutorials/00_introduction>` — Walk through a first hands-on tutorial
- :doc:`../faq` — Frequently asked questions
- :doc:`development` — For developers and code contributors
- :doc:`../api/newton` — Full API reference

:ref:`Full Index <genindex>`
