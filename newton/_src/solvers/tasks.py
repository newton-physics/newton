# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tasks for solvers (optional, through Warp's task groups).

A CUDA graph capture records a solver step as a chain. Inside a :class:`warp.ScopedTaskGroup`
opened in a capture, sections of code marked as tasks are recorded as branches of the graph,
which CUDA may run concurrently; their order is given by tokens. A solver chooses:

* It does nothing. Its caller wraps the whole step in one task.
* It sets ``records_tasks = True``, puts all of its launches in tasks, and runs its
  step in :func:`step_group`, which opens a task group while the step is being
  recorded in a capture::

      seq = scope_token()  # the sequence of the current group
      with warp_task(seq.rw()):  # ordered against every task that takes seq
          ...
      with warp_task(seq.read()):  # these two are independent
          ...
      with warp_task(seq.read()):
          ...
      with warp_task(seq.rw()):  # follows both
          ...

An application has nothing to do: a step recorded in a CUDA graph gets its branches, and a
step that is not recorded is the sequential step, since every construct then runs in place.
A group opened by the solver nests in whatever the caller has open: inside a caller's task
its branches stay inside that task. Setting ``records_tasks = False`` on a solver instance
gives the sequential step back. Captures with ``apic=True`` also stay sequential because APIC
cannot serialize task dependencies. With a Warp that has no task groups the constructs do nothing. Tasks that read the same token must not depend on each other; nothing checks it.
"""

import contextlib

import warp as wp

if hasattr(wp, "ScopedTaskGroup"):
    # What a group has seen of a token belongs to the group, so one token can stand
    # for "the sequence of the current group" in every group.
    _sequence = wp.TaskToken()

    def token():
        """Return a new token."""
        return wp.TaskToken()

    def scope_token():
        """Return the token that stands for the sequence of the current group."""
        return _sequence

    def warp_task(*deps):
        """Return a context manager for one task with the given token accesses."""
        return wp.ScopedTask(*deps)

    def _task_group():
        # APIC cannot save dependency sets. Decide before recording the first task,
        # since a failed task invalidates the whole capture.
        graph = wp.capture_get_graph()
        return wp.ScopedTaskGroup(enabled=graph is None or not graph.apic)

    @contextlib.contextmanager
    def step_group(solver):
        """Open the solver's task group on its device during CUDA graph capture."""
        if getattr(solver, "records_tasks", False):
            device = solver.model.device
            if device.is_cuda and device.stream.is_capturing:
                with wp.ScopedDevice(device), _task_group():
                    yield
                return
        yield

    @contextlib.contextmanager
    def scope(reads=(), writes=()):
        """A group of its own, ordered in the enclosing group by the tokens it reads and writes."""
        with wp.ScopedTask(*(t.read() for t in reads), *(t.rw() for t in writes)), _task_group():
            yield

else:  # a Warp without task groups: the constructs do nothing

    class _NullToken:
        def rw(self):
            return None

        def read(self):
            return None

    def token():
        """Return a new token."""
        return _NullToken()

    def scope_token():
        """Return the token that stands for the sequence of the current group."""
        return _NullToken()

    def step_group(solver):
        """Return the group one step of ``solver`` runs in: nothing without task groups."""
        return contextlib.nullcontext()

    def scope(reads=(), writes=()):
        """A group of its own, ordered in the enclosing group by the tokens it reads and writes."""
        return contextlib.nullcontext()

    def warp_task(*deps):
        """Return a context manager for one task with the given token accesses."""
        return contextlib.nullcontext()


def solver_step(solver, *deps):
    """Return the construct a caller wraps one solver step in.

    A group for a solver that records its own tasks (``records_tasks``), one task otherwise.
    ``deps`` are the dependencies of the step as a whole, in the caller's group.
    """
    if getattr(solver, "records_tasks", False):
        return scope(
            reads=[d.token for d in deps if d is not None and not d.exclusive],
            writes=[d.token for d in deps if d is not None and d.exclusive],
        )
    return warp_task(*(d for d in deps if d is not None))


__all__ = ["scope", "scope_token", "solver_step", "step_group", "token", "warp_task"]
