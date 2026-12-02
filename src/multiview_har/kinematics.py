"""Rigid-body kinematics used to check that the accelerometer and the gyroscope share the same axes.

For a vector v fixed in the world frame (here: gravity), its coordinates in the moving phone frame obey
    dv/dt = -omega x v,
where omega is the angular velocity expressed in the phone frame. If the gyroscope axes were permuted or
reversed with respect to the accelerometer axes, the relation would only hold after the corresponding
signed permutation of omega.
"""

from itertools import permutations, product

import numpy as np

AXES = ("x", "y", "z")


def signed_permutations() -> list[np.ndarray]:
    """The 48 matrices M (3! permutations x 2^3 sign choices) such that (M omega)_i = s_i * omega_{p(i)}.

    The identity comes first. 24 matrices are rotations (det = +1), 24 include a reflection (det = -1).
    """
    matrices = []
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            matrix = np.zeros((3, 3))
            matrix[np.arange(3), perm] = signs
            matrices.append(matrix)
    return matrices


def describe(matrix: np.ndarray) -> str:
    """Readable form of a signed permutation, e.g. '(+x, -z, +y)' for (omega_x, -omega_z, omega_y)."""
    parts = []
    for row in matrix:
        k = int(np.flatnonzero(row)[0])
        parts.append(("+" if row[k] > 0 else "-") + AXES[k])
    return "(" + ", ".join(parts) + ")"


def central_difference(x: np.ndarray, fs: float) -> np.ndarray:
    """Time derivative by central differences along axis 0: (x[t+1] - x[t-1]) * fs / 2, for t = 1..T-2."""
    return (x[2:] - x[:-2]) * fs / 2


def lowpass(x: np.ndarray, fs: float, cutoff: float) -> np.ndarray:
    """Ideal low-pass filter along axis 0 (Fourier coefficients above `cutoff` Hz set to zero)."""
    spectrum = np.fft.rfft(x, axis=0)
    spectrum[np.fft.rfftfreq(len(x), d=1 / fs) > cutoff] = 0
    return np.fft.irfft(spectrum, n=len(x), axis=0)


def predicted_derivative(omega: np.ndarray, vector: np.ndarray, mapping: np.ndarray | None = None) -> np.ndarray:
    """-(M omega) x v for each time step; omega and vector of shape (T, 3)."""
    if mapping is not None:
        omega = omega @ mapping.T
    return -np.cross(omega, vector)
