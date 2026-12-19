.. SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Frequently Asked Questions (FAQ)
================================

This FAQ addresses general questions about Newton. For technical questions and answers, please refer to `GitHub Discussions <https://github.com/newton-physics/newton/discussions>`_.

What is Newton?
---------------

Newton is an open-source, GPU-accelerated physics simulation engine for robotics and simulation research, built on `NVIDIA Warp <https://github.com/NVIDIA/warp>`_.

Newton is an umbrella project that brings many physics solvers together, including `MuJoCo Warp <https://github.com/google-deepmind/mujoco_warp>`_, Kamino, Steel, VBD, implicit MPM, Style3D, Featherstone, and XPBD. Around the solvers, it provides a modular, extensible toolbox for building simulators: shared model and state abstractions, OpenUSD, MJCF, and URDF import, collision detection, sensors, and viewers. Solvers that support a scene can be swapped, or coupled in one simulation. See the :doc:`solvers guide <solvers/index>`.

Newton is a `Linux Foundation <https://www.linuxfoundation.org/>`_ project initiated by `Disney Research <https://www.disneyresearch.com/>`_, `Google DeepMind <https://deepmind.google/>`_, and `NVIDIA <https://www.nvidia.com/>`_. The project is community-built and maintained under the permissive `Apache-2.0 license <https://github.com/newton-physics/newton/blob/main/LICENSE.md>`_.

What is the difference between Warp and Newton?
-----------------------------------------------

`Warp <https://github.com/NVIDIA/warp>`_ is a Python framework for writing high-performance, differentiable GPU kernels for physics simulation and spatial computing. Newton is a full physics engine built on Warp that adds high-level simulation APIs, interchangeable solvers, and asset I/O for robotics.

Does Newton support coupling of solvers for multiphysics or co-simulation?
--------------------------------------------------------------------------

Yes. Newton provides an experimental coupled-solver framework for partitioning a
shared :class:`Model` across multiple solvers. It supports two-way proxy
coupling through virtual bodies or particles, and symmetric ADMM coupling for
joints, particle-body attachments, and frictional contacts. See
:doc:`Coupled Solvers <concepts/coupling>` for the architecture, examples,
solver-specific behavior, and current limitations.

Does Newton support MuJoCo simulation?
--------------------------------------

Newton leverages `MuJoCo Warp <https://github.com/google-deepmind/mujoco_warp>`_ as a key solver, which is a reimplementation of MuJoCo in Warp for GPU acceleration, developed and maintained by Google DeepMind and NVIDIA.

Newton can import assets in MJCF, URDF, and OpenUSD formats, making it compatible with MuJoCo at both asset and solver levels.

Is Newton exposed and accessible in Isaac Lab and Isaac Sim?
------------------------------------------------------------

Yes, an experimental Newton integration is available in Isaac Lab and under active development. Initial training environments include quadruped and biped locomotion, and basic manipulation. Read more on `the integration <https://isaac-sim.github.io/IsaacLab/main/source/experimental-features/newton-physics-integration/index.html>`_.

Newton integration with Isaac Sim as a physics backend is under development.

Is Newton a standalone framework?
---------------------------------

Yes, Newton and its modern Python API can be used as a standalone simulation framework. See the :doc:`api/newton` or the `Quickstart Guide <https://github.com/newton-physics/newton?tab=readme-ov-file#quickstart>`_ for more information.

How can I visualize and debug Newton simulations?
-------------------------------------------------

Newton's viewers support live inspection, explicit contact and diagnostic
overlays, timeline inspection, and persistent state-snapshot recording with
visual playback. See :doc:`Viewers and Debugging <guide/visualization>` for
available workflows and their current capture limitations.

For rich real-time graphics, users commonly pair Newton with Isaac Lab, which provides advanced rendering. Users can also export simulation outputs to a time-sampled USD that can be visualized, for example, in `NVIDIA Omniverse <https://www.nvidia.com/en-us/omniverse/>`_ or `Isaac Sim <https://developer.nvidia.com/isaac/sim>`_.

How can I control Newton's console output?
------------------------------------------

Newton logs diagnostics through the standard :mod:`logging` module under the
``newton`` logger and emits warnings with the categories
:class:`~newton.NewtonWarning` and :class:`~newton.NewtonDeprecationWarning`. Without logging configuration, Newton prints
``INFO`` records to stdout and warnings and errors to stderr. To hide, route,
or filter this output, see :doc:`Logging and Warnings <guide/diagnostics>`.

How can I contribute to Newton?
-------------------------------

Newton welcomes community contributions. Please see the `Contribution Guide <https://github.com/newton-physics/newton/blob/main/CONTRIBUTING.md>`_ and :doc:`guide/development` Guide for more information.

Can I use Newton to develop my own custom solver?
-------------------------------------------------

Yes, Newton is designed to be highly extensible, supporting custom solvers, integrators, and numerical methods within its modular architecture.

What is PhysX?
--------------

`PhysX <https://github.com/NVIDIAGameWorks/PhysX>`_ is an open-source, multi-physics SDK that provides scalable simulation across CPUs and GPUs, widely used for industrial digital-twin simulation in Omniverse, and robotics simulation in Isaac Sim and Isaac Lab.

It features a unified simulation framework for reduced-coordinate articulations and rigid bodies, deformable bodies and cloth (FEM), fluids/particles (PBD), vehicle dynamics, and character controllers.

Will Newton replace PhysX?
--------------------------

No, the two engines serve different primary goals: Newton targets robot learning and extensible multiphysics with differentiability, while PhysX focuses on industrial digital-twin simulation as a mature, multi-platform real-time physics SDK that is actively maintained and updated.

Isaac Lab's experimental Newton integration does not support PhysX, but Isaac Lab plans to continue supporting PhysX as a simulation backend.

Can PhysX work in Newton?
-------------------------

No. However, different approaches for supporting PhysX as a Newton solver option are under consideration.

I used ``warp.sim``. How do I move to Newton?
---------------------------------------------

``warp.sim`` was a simulation module in Warp that predates Newton. It was removed in Warp 1.10. The :doc:`migration` maps its classes and functions to their Newton equivalents.
