# How it works (Python demo pipeline)

This page describes the Python synthetic-demo pipeline. The web app
(`index.html` / `web/index.html`) uses the v3 model trained on real measured
spectra plus reference database search-match for compound identification;
see the README honesty note.

1. **Baseline correction** removes instrument drift (rolling minimum +
   Savitzky-Golay smoothing).
2. **Peak detection** uses prominence-based `scipy.signal.find_peaks`, tuned
   per technique (NMR lines are narrow, IR bands are broad).
3. **Assignment** matches each peak to the nearest library band
   (e.g. 1715 cm-1 -> C=O stretch; 35.5 degrees -> (311) plane).
4. **Classification** bins detected peaks into a feature vector and applies a
   nearest-centroid ML classifier trained on labelled spectra, returning a
   confidence score.
5. **Scoring**: because synthetic ground truth is known, precision/recall and
   held-out accuracy are measured on every run.

Next steps with real lab data: CSV/JCAMP loaders, larger compound libraries,
RandomForest / 1D-CNN classifiers, and a web upload interface.
