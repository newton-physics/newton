# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sequential fallback for Warp versions that predate warp.tasks."""

from contextlib import nullcontext


class Token:
    def read(self):
        return None

    def rw(self):
        return None


def Task(*accesses):
    return nullcontext()


def TaskGroup(*, enabled, on_unsupported):
    return nullcontext()
