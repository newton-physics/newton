# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""
The geometry module of Kamino, providing data types and operations for discrete contacts.

This module provides a front-end defined by:

- :class:`ContactMode`:
    An enumeration defining the different modes a contact can be in, such as `OPEN`,
    `STICKING`, and `SLIDING`, and defines utilities for computing contacts modes.

- :class:`ContactsKaminoData`:
    A simple dataclass defining the data layout and contents of discrete contacts.

- :class:`ContactsKamino`:
    A data interface class for allocating and managing contacts data. This
    serves as the container into which Newton contacts are converted.

- :class:`ContactAggregation`:
    Aggregates per-contact data into per-body and per-geometry summaries.
"""

from .aggregation import ContactAggregation, ContactAggregationData
from .contacts import ContactMode, ContactsKamino, ContactsKaminoData

###
# Module interface
###

__all__ = [
    "ContactAggregation",
    "ContactAggregationData",
    "ContactMode",
    "ContactsKamino",
    "ContactsKaminoData",
]
