#!/usr/bin/env python3
"""AI Spectra Assistant — live demo.

Generates one unknown NMR, IR and XRD spectrum, runs the full pipeline
(baseline -> smoothing -> peak detection -> assignment -> ML classification),
prints a results table, saves graphs to results/ and metrics to report.json.
Manual comparison: an experienced chemist typically needs ~20-40 minutes per
spectrum for peak picking + assignment; that figure is an estimate, the AI
time below is measured.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spectra_assistant.generator import generate, training_set, LIBRARIES
from spectra_assistant.analysis import (detect_peaks, assign_peaks,
                                        SpectraClassifier, score_detection)

UNKNOWN = {"NMR": "Aromatic ester-like", "IR": "Ketone-like", "XRD": "Cubic oxide-like"}
RESULTS = Path(__file__).parent / "results"

def plot(spec, peaks, corrected, path):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(spec.x, spec.y, color="#9db8d2", lw=1, label="Raw spectrum")
    ax.plot(spec.x, corrected, color="#0b5fa5", lw=1.6, label="Baseline-corrected")
    for pos, h in peaks:
        ax.plot([pos], [h], "v", color="#e4572e", ms=9)
        ax.annotate(f"{pos:.2f}", (pos, h), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color="#e4572e")
    ax.set_xlabel(spec.x_label); ax.set_ylabel("Intensity (a.u.)")
    ax.set_title(f"{spec.kind} — AI peak detection ({len(peaks)} peaks)")
    if spec.kind in ("NMR", "IR"):
        ax.invert_xaxis()  # chemists read NMR/IR right-to-left
    ax.legend(frameon=False); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(path, dpi=160); plt.close(fig)

def main():
    RESULTS.mkdir(exist_ok=True)
    report = {}
    print("=" * 72)
    print("AI SPECTRA ASSISTANT — NMR / IR / XRD peak detection + classification")
    print("=" * 72)
    for kind, compound in UNKNOWN.items():
        t0 = time.perf_counter()
        clf = SpectraClassifier().fit(training_set(kind, per_class=40))
        spec = generate(kind, compound, seed=2026)   # the "unknown" sample
        peaks, corrected = detect_peaks(spec)
        assigned = assign_peaks(spec, peaks)
        pred, conf, all_conf = clf.predict(spec)
        precision, recall = score_detection(spec, peaks)
        elapsed = time.perf_counter() - t0
        plot(spec, peaks, corrected, RESULTS / f"{kind.lower()}-analysis.png")
        print(f"\n[{kind}] unknown sample analysed in {elapsed:.2f}s "
              f"(incl. training on 120 spectra)")
        for a in assigned:
            print(f"   peak {a['position']:>9}  height {a['height']:.2f}  -> {a['assignment']}")
        print(f"   ML classification : {pred}  ({conf}% confidence)  {all_conf}")
        print(f"   True compound     : {compound}   "
              f"{'CORRECT' if pred == compound else 'WRONG'}")
        print(f"   Peak detection    : precision {precision}  recall {recall}")
        report[kind] = {"true": compound, "predicted": pred, "confidence": conf,
                        "peaks": assigned, "precision": precision, "recall": recall,
                        "seconds_incl_training": round(elapsed, 2)}
    # held-out accuracy across all classes
    print("\nHeld-out classification accuracy (30 fresh spectra per kind):")
    for kind in UNKNOWN:
        clf = SpectraClassifier().fit(training_set(kind, per_class=40))
        correct = total = 0
        for comp in LIBRARIES[kind]:
            for j in range(10):
                s = generate(kind, comp, seed=90000 + j * 13, noise=0.02, jitter=0.6)
                correct += clf.predict(s)[0] == comp; total += 1
        acc = round(correct / total * 100, 1)
        report[kind]["heldout_accuracy_pct"] = acc
        print(f"   {kind}: {correct}/{total} = {acc}%")
    (RESULTS / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nGraphs + report.json saved in {RESULTS}/")
    print("Manual peak picking + assignment: ~20-40 min/spectrum (estimate).")
    print("AI: seconds, with measured precision/recall above.")

if __name__ == "__main__":
    main()
