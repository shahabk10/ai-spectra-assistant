"""Peak detection, assignment and ML classification of spectra.

Pipeline (the same steps a chemist does by hand, automated):
  1. baseline correction (rolling minimum + smoothing)
  2. Savitzky-Golay smoothing
  3. peak detection (scipy.signal.find_peaks, prominence based)
  4. assignment: nearest library band within tolerance
  5. classification: nearest-centroid ML classifier trained on synthetic
     spectra (feature = detected peak positions/heights binned on a grid).
     Nearest-centroid is a real, simple ML model; with real lab data the same
     features feed RandomForest / 1D-CNN without changing the pipeline.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import find_peaks, savgol_filter
from .generator import LIBRARIES, RANGES, WIDTH, Spectrum

def baseline_correct(y: np.ndarray, window: int = 151) -> np.ndarray:
    pad = window // 2
    padded = np.pad(y, pad, mode="edge")
    mins = np.array([padded[i:i + window].min() for i in range(len(y))])
    base = savgol_filter(mins, 51, 2)
    return np.clip(y - base, 0, None)

def detect_peaks(spec: Spectrum):
    y = baseline_correct(spec.y)
    y = savgol_filter(y, 11, 3)
    span = spec.x[-1] - spec.x[0]
    distance = max(5, int(len(spec.x) * WIDTH[spec.kind] * 2.2 / span))
    idx, props = find_peaks(y, prominence=0.08, distance=distance)
    peaks = [(float(spec.x[i]), float(y[i])) for i in idx]
    return peaks, y

def assign_peaks(spec: Spectrum, peaks):
    """Match detected peaks to the closest library assignment."""
    tol = WIDTH[spec.kind] * 6
    library = [(p, name, comp) for comp, bands in LIBRARIES[spec.kind].items()
               for p, name in bands]
    out = []
    for pos, height in peaks:
        best = min(library, key=lambda b: abs(b[0] - pos))
        label = best[1] if abs(best[0] - pos) <= tol else "unassigned"
        out.append({"position": round(pos, 3), "height": round(height, 3),
                    "assignment": label})
    return out

def _features(spec: Spectrum, peaks, bins: int = 60) -> np.ndarray:
    lo, hi = RANGES[spec.kind][0], RANGES[spec.kind][1]
    feat = np.zeros(bins)
    for pos, height in peaks:
        b = min(bins - 1, max(0, int((pos - lo) / (hi - lo) * bins)))
        feat[b] = max(feat[b], height)
    return feat

class SpectraClassifier:
    """Nearest-centroid ML classifier over peak-pattern features."""
    def fit(self, spectra):
        self.classes_ = sorted({s.compound for s in spectra})
        self.centroids_ = {}
        for c in self.classes_:
            feats = [_features(s, detect_peaks(s)[0]) for s in spectra if s.compound == c]
            self.centroids_[c] = np.mean(feats, axis=0)
        return self

    def predict(self, spec: Spectrum):
        feat = _features(spec, detect_peaks(spec)[0])
        dists = {c: float(np.linalg.norm(feat - cen)) for c, cen in self.centroids_.items()}
        ranked = sorted(dists.items(), key=lambda kv: kv[1])
        # softmax over negative distance = a readable confidence
        d = np.array([v for _, v in ranked])
        conf = np.exp(-(d - d.min()) * 6); conf = conf / conf.sum()
        return ranked[0][0], round(float(conf[0]) * 100, 1), \
            {c: round(float(p) * 100, 1) for (c, _), p in zip(ranked, conf)}

def score_detection(spec: Spectrum, peaks):
    """Precision/recall of detected peaks vs known ground truth."""
    tol = WIDTH[spec.kind] * 4
    matched = sum(1 for tp, _ in spec.true_peaks
                  if any(abs(tp - p) <= tol for p, _ in peaks))
    recall = matched / max(1, len(spec.true_peaks))
    precision = matched / max(1, len(peaks))
    return round(precision, 3), round(recall, 3)
