"""15-node quadratic prism (wedge) element - shape functions and derivatives.

Natural coordinates
-------------------
* ``r, s`` : area (barycentric) coordinates of the triangular base. The
  third area coordinate is ``u = 1 - r - s``.
* ``t``    : raw height parameter, linearly mapped to the standard interval
  ``[-1, 1]`` with ``z = 2*t - 1`` before evaluation.

Node numbering (15 nodes)
-------------------------
* ``0-2``   bottom corner nodes       (``z = -1``)
* ``3-5``   top corner nodes          (``z = +1``)
* ``6-8``   bottom edge midpoints     (``z = -1``)
* ``9-11``  top edge midpoints        (``z = +1``)
* ``12-14`` vertical edge midpoints   (``z = 0``)

The returned derivatives are taken with respect to the *mapped* height
coordinate ``z = 2*t - 1`` (i.e. ``dN/dz``), not the raw parameter ``t``.
"""

import numpy as np


def _helpers(r, s, t):
    """Compute the auxiliary variables used by every shape function."""
    u = 1.0 - r - s
    z = 2.0 * t - 1.0
    z_m = 1.0 - z       # = 2 * (1 - t)
    z_p = 1.0 + z       # = 2 * t
    z_2 = 1.0 - z * z   # = 4 * t * (1 - t)
    return u, z, z_m, z_p, z_2


def shape_functions(r, s, t):
    """Evaluate the 15 quadratic prism shape functions ``N_i``.

    Parameters
    ----------
    r, s : float
        Area coordinates of the triangular base.
    t : float
        Raw height parameter (mapped to ``z = 2*t - 1`` internally).

    Returns
    -------
    numpy.ndarray
        Shape ``(15,)`` array of shape function values.
    """
    u, z, z_m, z_p, z_2 = _helpers(r, s, t)
    return np.array([
        0.5 * (u * (2.0 * u - 1.0) * z_m - u * z_2),      # N0
        0.5 * (r * (2.0 * r - 1.0) * z_m - r * z_2),      # N1
        0.5 * (s * (2.0 * s - 1.0) * z_m - s * z_2),      # N2
        0.5 * (u * (2.0 * u - 1.0) * z_p - u * z_2),      # N3
        0.5 * (r * (2.0 * r - 1.0) * z_p - r * z_2),      # N4
        0.5 * (s * (2.0 * s - 1.0) * z_p - s * z_2),      # N5
        2.0 * r * u * z_m,                                 # N6
        2.0 * r * s * z_m,                                 # N7
        2.0 * s * u * z_m,                                 # N8
        2.0 * r * u * z_p,                                 # N9
        2.0 * r * s * z_p,                                 # N10
        2.0 * s * u * z_p,                                 # N11
        u * z_2,                                           # N12
        r * z_2,                                           # N13
        s * z_2,                                           # N14
    ], dtype=float)


def shape_function_derivatives(r, s, t):
    """Evaluate ``dN_i/dr``, ``dN_i/ds`` and ``dN_i/dz`` for all nodes.

    The third column is the derivative with respect to the *mapped* height
    coordinate ``z = 2*t - 1`` (not the raw parameter ``t``).

    Returns
    -------
    numpy.ndarray
        Shape ``(15, 3)`` array whose rows are
        ``(dN_i/dr, dN_i/ds, dN_i/dz)`` for ``i = 0..14``.
    """
    u, z, z_m, z_p, z_2 = _helpers(r, s, t)
    return np.array([
        (-0.5 * ((4.0 * u - 1.0) * z_m - z_2),
         -0.5 * ((4.0 * u - 1.0) * z_m - z_2),
         0.5 * (-u * (2.0 * u - 1.0) + 2.0 * u * z)),      # node 0
        (0.5 * ((4.0 * r - 1.0) * z_m - z_2),
         0.0,
         0.5 * (-r * (2.0 * r - 1.0) + 2.0 * r * z)),      # node 1
        (0.0,
         0.5 * ((4.0 * s - 1.0) * z_m - z_2),
         0.5 * (-s * (2.0 * s - 1.0) + 2.0 * s * z)),      # node 2
        (-0.5 * ((4.0 * u - 1.0) * z_p - z_2),
         -0.5 * ((4.0 * u - 1.0) * z_p - z_2),
         0.5 * (u * (2.0 * u - 1.0) + 2.0 * u * z)),       # node 3
        (0.5 * ((4.0 * r - 1.0) * z_p - z_2),
         0.0,
         0.5 * (r * (2.0 * r - 1.0) + 2.0 * r * z)),       # node 4
        (0.0,
         0.5 * ((4.0 * s - 1.0) * z_p - z_2),
         0.5 * (s * (2.0 * s - 1.0) + 2.0 * s * z)),       # node 5
        (2.0 * (u - r) * z_m, -2.0 * r * z_m, -2.0 * r * u),  # node 6
        (2.0 * s * z_m, 2.0 * r * z_m, -2.0 * r * s),         # node 7
        (-2.0 * s * z_m, 2.0 * (u - s) * z_m, -2.0 * s * u),  # node 8
        (2.0 * (u - r) * z_p, -2.0 * r * z_p, 2.0 * r * u),  # node 9
        (2.0 * s * z_p, 2.0 * r * z_p, 2.0 * r * s),         # node 10
        (-2.0 * s * z_p, 2.0 * (u - s) * z_p, 2.0 * s * u),  # node 11
        (-z_2, -z_2, -2.0 * u * z),                          # node 12
        (z_2, 0.0, -2.0 * r * z),                           # node 13
        (0.0, z_2, -2.0 * s * z),                           # node 14
    ], dtype=float)
