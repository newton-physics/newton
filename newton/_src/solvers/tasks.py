# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tasks for solvers (optional, through Warp's task groups).

A CUDA graph capture records a solver step as a chain. Inside a :class:`warp.ScopedTaskGroup`
opened in a capture, sections of code marked as tasks are recorded as branches of the graph,
which CUDA may run concurrently; their order is given by tokens. A solver chooses:

* It does nothing. Its caller wraps the whole step in one task.
* It sets ``records_tasks = True`` and puts all of its launches in tasks. Its
  caller then calls it from a group, not from inside a task::

      seq = scope_token()  # the sequence of the current group
      with warp_task(seq.rw()):  # ordered against every task that takes seq
          ...
      with warp_task(seq.read()):  # these two are independent
          ...
      with warp_task(seq.read()):
          ...
      with warp_task(seq.rw()):  # follows both
          ...

Unless the application opened a task group in a capture, every construct runs in place and
the step is the sequential step. The same holds inside a task: a solver with
``records_tasks`` that is called from one runs as part of it, and with a Warp that has no
task groups the constructs do nothing. Tasks that read the same token must not depend on
each other; nothing checks it.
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

    @contextlib.contextmanager
    def scope(reads=(), writes=()):
        """A group of its own, ordered in the enclosing group by the tokens it reads and writes."""
        with wp.ScopedTask(*(t.read() for t in reads), *(t.rw() for t in writes)), wp.ScopedTaskGroup():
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


__all__ = ["scope", "scope_token", "solver_step", "token", "warp_task"]
