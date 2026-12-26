# Changelog

## 3.1.0 — 2026-12-26
- Compound identification is now database-search-match-first whenever a
  reference matches strongly (always for written document peaks): the IR
  amides teaching PDF identifies as Primary amide (benzamide-like), not
  Aromatic hydrocarbon; benzamide-like 1H/13C samples and the XRD spinel
  sample (Magnetite) also identify correctly. ML result is shown when it
  disagrees.
- Fixed XRD peak assignments (reference-phase reflections, previously all
  "unassigned"), XRD purity (was 5%), purity from peaks matched to the
  identified reference, and purity from written document peaks now honestly
  reports "cannot estimate" instead of a false number.
- Fixed document-peak extraction picking isotope labels (1H/13C) and
  mass/page numbers; height normalisation for peak lists on any scale.
- Added Magnetite, Rutile, Corundum and Fluorite XRD references.
- Root `index.html` synced with `web/index.html` (root was the old synthetic
  model with 98.8% claims); README accuracy tables labelled real vs synthetic.
- Added `tests/test_web_spectra.js` thorough web test suite.

## 2.1.0 — 2026-12-26
- World-class colourful frontend redesign (same embedded trained ML weights):
  gradient hero with held-out accuracy stats and animated spectrum line,
  per-modality colour cards (IR / ¹H / ¹³C / XRD), 3-step analyser with
  question chips, drag-and-drop PDF/PPTX/CSV/TXT upload, sample spectra,
  modality selector with auto-detect.
- Question-specific answers only (peaks / functional groups / compound ID /
  structure / purity / assignments), labelled canvas spectrum graph with
  grid, axes and strongest-peak labels, tables with intensity bars,
  confidence bars, functional-group cards, purity gauge, copy-summary and
  peaks-CSV export, optional 1–2 page PDF report via print styles.
- Fixed PDF text extraction to be byte-accurate (stream inflation on raw
  bytes; the previous latin1 decode corrupted some compressed PDFs).
- JS verified with Node test suites (model predictions, intent routing,
  parsing/peak-picking, PDF/PPTX extraction, DOM analyse flow).

## 2.0.0 — 2026-12-26
- Trained ML v2, question-specific frontend, PDF/PPTX upload, Colab notebook.

## 1.0.0 — 2026-12-25
- Synthetic NMR/IR/XRD generator with known ground-truth peaks.
- Baseline correction, peak detection, library assignment.
- Nearest-centroid ML classifier; held-out accuracy NMR 100%, IR 86.7%, XRD 100%.
- Demo CLI, result graphs, report.json, tests, demo video builder.
