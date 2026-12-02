"""Tests of the spectral estimates (src/multiview_har/spectral.py)."""

import numpy as np
import pytest

from multiview_har.spectral import autocorrelation, band_power, dominant_period, periodogram, welch

FS = 50.0


def sine(frequency, n, amplitude=1.0):
    return amplitude * np.sin(2 * np.pi * frequency * np.arange(n) / FS)


def test_peak_at_the_frequency_of_a_pure_sine():
    freqs, psd = periodogram(sine(50 / 128 * 5, 128), FS)  # exactly on bin 5 (1.953 Hz)
    assert freqs[np.argmax(psd)] == pytest.approx(50 / 128 * 5)


def test_parseval_with_a_rectangular_window():
    x = np.random.default_rng(0).normal(size=128)
    freqs, psd = periodogram(x, FS, window="boxcar")
    assert psd.sum() * (freqs[1] - freqs[0]) == pytest.approx(x.var())


def test_sine_power_is_half_the_squared_amplitude():
    freqs, psd = welch(sine(2.0, 5000, amplitude=3.0), FS, nperseg=500)[:2]
    assert band_power(freqs, psd, 1.0, 3.0) == pytest.approx(3.0 ** 2 / 2, rel=0.02)


def test_welch_counts_segments_and_handles_short_signals():
    assert welch(np.zeros(512), FS, nperseg=256)[2] == 3  # starts at 0, 128, 256
    assert welch(np.zeros(100), FS, nperseg=256)[2] == 0


def test_autocorrelation_of_a_periodic_signal():
    x = sine(2.0, 500)  # period 0.5 s = 25 samples
    r = autocorrelation(x, 30)
    assert r[0] == pytest.approx(1.0)
    assert np.argmax(r[10:]) + 10 == 25
    period, value = dominant_period(x, FS, min_period=0.3, max_period=0.8)
    assert period == pytest.approx(0.5)
    assert value > 0.9
