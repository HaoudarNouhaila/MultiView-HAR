"""Tests of the kinematic relation used to check the sensor axes (src/multiview_har/kinematics.py)."""

import numpy as np
import pytest

from multiview_har.kinematics import (
    central_difference,
    describe,
    lowpass,
    predicted_derivative,
    signed_permutations,
)

FS = 50.0


def rotation_matrix(axis_angle):
    """Rodrigues formula: rotation of angle |a| around the unit axis a / |a|."""
    angle = np.linalg.norm(axis_angle)
    if angle == 0:
        return np.eye(3)
    k = axis_angle / angle
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


def simulated_gravity(n=2000, seed=0):
    """Phone rotating with a smooth angular velocity omega (phone frame); gravity is fixed in the world frame."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    omega = np.column_stack([0.8 * np.sin(2 * np.pi * f * t + p) for f, p in zip(rng.uniform(0.2, 1.0, 3), rng.uniform(0, 6, 3))])
    world_gravity = np.array([0.0, 0.0, 1.0])
    orientation = np.eye(3)  # phone-to-world rotation
    gravity = np.empty((n, 3))
    for i in range(n):
        gravity[i] = orientation.T @ world_gravity
        orientation = orientation @ rotation_matrix(omega[i] / FS)
    return omega, gravity


def test_there_are_48_signed_permutations_and_the_identity_is_first():
    matrices = signed_permutations()
    assert len(matrices) == 48
    assert np.array_equal(matrices[0], np.eye(3))
    assert sum(np.isclose(np.linalg.det(m), 1) for m in matrices) == 24
    assert describe(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])) == "(+x, -z, +y)"


def test_gravity_derivative_follows_minus_omega_cross_gravity():
    omega, gravity = simulated_gravity()
    observed = central_difference(gravity, FS)
    errors = []
    for mapping in signed_permutations():
        predicted = predicted_derivative(omega[1:-1], gravity[1:-1], mapping)
        errors.append(np.mean((observed - predicted) ** 2))
    assert int(np.argmin(errors)) == 0              # the identity explains the data best
    assert errors[0] < 0.01 * np.mean(observed ** 2)


def test_lowpass_keeps_slow_and_removes_fast_components():
    t = np.arange(1000) / FS
    slow, fast = np.sin(2 * np.pi * 0.2 * t), np.sin(2 * np.pi * 5.0 * t)
    filtered = lowpass(np.column_stack([slow + fast]), FS, cutoff=1.0)[:, 0]
    assert filtered == pytest.approx(slow, abs=1e-6)
