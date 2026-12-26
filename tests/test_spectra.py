import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from spectra_assistant.generator import generate, training_set, LIBRARIES
from spectra_assistant.analysis import detect_peaks, assign_peaks, SpectraClassifier, score_detection

def test_peak_detection_finds_true_peaks():
    for kind, comp in [("NMR", "Ethanol-like"), ("IR", "Ketone-like"), ("XRD", "Metal-like (fcc)")]:
        spec = generate(kind, comp, seed=5)
        peaks, _ = detect_peaks(spec)
        precision, recall = score_detection(spec, peaks)
        assert recall >= 0.8 and precision >= 0.8, (kind, precision, recall)

def test_assignments_are_named():
    spec = generate("IR", "Ketone-like", seed=5)
    assigned = assign_peaks(spec, detect_peaks(spec)[0])
    assert any(a["assignment"] == "C=O stretch" for a in assigned)

def test_classifier_accuracy():
    for kind in LIBRARIES:
        clf = SpectraClassifier().fit(training_set(kind, per_class=25))
        correct = total = 0
        for comp in LIBRARIES[kind]:
            for j in range(6):
                s = generate(kind, comp, seed=50000 + j * 7, noise=0.02, jitter=0.6)
                correct += clf.predict(s)[0] == comp; total += 1
        assert correct / total >= 0.8, (kind, correct, total)

def test_generator_ground_truth():
    spec = generate("XRD", "Cubic oxide-like", seed=1)
    assert len(spec.true_peaks) == 5 and len(spec.x) == len(spec.y)

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("All tests passed.")
