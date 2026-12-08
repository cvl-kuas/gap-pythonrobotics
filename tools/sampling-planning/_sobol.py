"""Two-dimensional Sobol low-discrepancy sequence.

Ported from PythonRobotics (https://github.com/AtsushiSakai/PythonRobotics):
``PathPlanning/RRT/sobol/sobol.py`` (``i4_sobol``; Python version by Corrado
Chisari of John Burkardt's MATLAB port of Bennett Fox's FORTRAN77 code), as
used by ``PathPlanning/RRT/rrt_with_sobol_sampler.py``.

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).

Only the first two dimensions are needed, so the direction-number tables
reduce to: dimension 1 uses ``m_j = 1``; dimension 2 (primitive polynomial
``x + 1``) uses ``m_j = m_{j-1} xor 2 m_{j-1}`` (1, 3, 5, 15, 17, ...). The
generator is a local object, not module state, and yields exactly upstream's
points for seeds 0, 1, 2, ... (the first one is ``(0, 0)``).
"""

from __future__ import annotations

_BITS = 30  # upstream: maxcol = i4_bit_hi1(2**30 - 1)


def sequence():
    """Yield the points ``(u, v)`` in ``[0, 1)^2`` of the 2D Sobol sequence."""
    m2 = [1]
    for _ in range(1, _BITS):
        m2.append(m2[-1] ^ (2 * m2[-1]))
    v1 = [1 << (_BITS - 1 - j) for j in range(_BITS)]
    v2 = [m2[j] << (_BITS - 1 - j) for j in range(_BITS)]
    scale = 1.0 / (1 << _BITS)
    q1 = q2 = 0
    n = 0
    while True:
        yield q1 * scale, q2 * scale
        low_zero = 0  # index of the lowest zero bit of n (Gray-code step)
        k = n
        while k & 1:
            k >>= 1
            low_zero += 1
        if low_zero >= _BITS:
            raise OverflowError("Sobol sequence exhausted")
        q1 ^= v1[low_zero]
        q2 ^= v2[low_zero]
        n += 1
