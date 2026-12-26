"""Synthetic NMR / IR / XRD spectra with known ground-truth peaks.

Honesty note: real instrument files are not bundled, so the demo generates
physically-shaped synthetic spectra (Lorentzian NMR lines, Gaussian IR bands,
pseudo-Voigt XRD reflections) plus baseline drift and noise. Every peak's true
position is known, which lets us *measure* detection accuracy instead of
claiming it. Swap `generate()` for a CSV/JCAMP loader to use real lab data;
the analysis pipeline does not change.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

@dataclass
class Spectrum:
    kind: str                 # "NMR" | "IR" | "XRD"
    x: np.ndarray
    y: np.ndarray
    x_label: str
    true_peaks: list = field(default_factory=list)  # [(position, label)]
    compound: str = ""

# Reference peak libraries: (position, assignment)
LIBRARIES = {
    "NMR": {  # 1H chemical shift, ppm
        "Ethanol-like": [(1.20, "CH3 triplet"), (3.65, "CH2 quartet"), (2.60, "OH singlet")],
        "Acetone-like": [(2.10, "CH3 singlet (x2)")],
        "Aromatic ester-like": [(7.35, "Ar-H"), (8.05, "Ar-H ortho"), (3.90, "OCH3"), (2.40, "Ar-CH3")],
    },
    "IR": {  # wavenumber cm-1
        "Alcohol-like": [(3350, "O-H stretch"), (2950, "C-H stretch"), (1050, "C-O stretch")],
        "Ketone-like": [(2950, "C-H stretch"), (1715, "C=O stretch"), (1360, "CH3 bend")],
        "Amine-like": [(3400, "N-H stretch"), (2920, "C-H stretch"), (1600, "N-H bend"), (1120, "C-N stretch")],
    },
    "XRD": {  # 2-theta degrees, Cu K-alpha style
        "Cubic oxide-like": [(30.2, "(220)"), (35.5, "(311)"), (43.1, "(400)"), (57.0, "(511)"), (62.6, "(440)")],
        "Layered hydroxide-like": [(11.3, "(003)"), (22.7, "(006)"), (34.4, "(012)"), (60.1, "(110)")],
        "Metal-like (fcc)": [(38.1, "(111)"), (44.3, "(200)"), (64.4, "(220)"), (77.5, "(311)")],
    },
}
RANGES = {"NMR": (0.0, 10.0, 2000, "Chemical shift (ppm)"),
          "IR": (400.0, 4000.0, 3600, "Wavenumber (cm⁻¹)"),
          "XRD": (5.0, 80.0, 3000, "2θ (degrees)")}
WIDTH = {"NMR": 0.03, "IR": 28.0, "XRD": 0.18}

def _peak_shape(kind, x, centre, width, amp):
    if kind == "NMR":   # Lorentzian
        return amp * width**2 / ((x - centre) ** 2 + width**2)
    if kind == "IR":    # Gaussian band
        return amp * np.exp(-0.5 * ((x - centre) / width) ** 2)
    # XRD pseudo-Voigt (50/50)
    return amp * (0.5 * np.exp(-0.5 * ((x - centre) / width) ** 2)
                  + 0.5 * width**2 / ((x - centre) ** 2 + width**2))

def generate(kind: str, compound: str, seed: int = 42,
             noise: float = 0.012, jitter: float = 0.35) -> Spectrum:
    """One synthetic spectrum. Peak positions jitter by up to `jitter` widths,
    amplitudes vary, baseline drifts — like a real measurement, not a cartoon."""
    rng = np.random.default_rng(seed)
    lo, hi, n, label = RANGES[kind]
    x = np.linspace(lo, hi, n)
    y = 0.04 + 0.03 * np.sin((x - lo) / (hi - lo) * 3.1)  # baseline drift
    true = []
    for pos, name in LIBRARIES[kind][compound]:
        p = pos + rng.normal(0, jitter * WIDTH[kind])
        amp = rng.uniform(0.45, 1.0)
        y = y + _peak_shape(kind, x, p, WIDTH[kind] * rng.uniform(0.85, 1.2), amp)
        true.append((float(p), name))
    y = y + rng.normal(0, noise, n)
    return Spectrum(kind, x, np.clip(y, 0, None), label, true, compound)

def training_set(kind: str, per_class: int = 40, seed: int = 7):
    """Labelled synthetic spectra used to train the template classifier."""
    out = []
    for i, compound in enumerate(LIBRARIES[kind]):
        for j in range(per_class):
            out.append(generate(kind, compound, seed=seed + i * 1000 + j,
                                noise=0.02, jitter=0.6))
    return out
