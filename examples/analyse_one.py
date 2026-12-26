"""Analyse a single spectrum in a few lines."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from spectra_assistant.generator import generate, training_set
from spectra_assistant.analysis import detect_peaks, assign_peaks, SpectraClassifier

spec = generate("IR", "Alcohol-like", seed=99)
peaks, _ = detect_peaks(spec)
print(assign_peaks(spec, peaks))
clf = SpectraClassifier().fit(training_set("IR"))
print(clf.predict(spec))
