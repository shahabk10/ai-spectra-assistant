# SpectraAI Analytics 🔬

**Trained machine learning for inorganic & analytical chemistry spectra —
IR, ¹H NMR, ¹³C NMR and XRD.**

Upload a spectrum (PDF, PPTX, CSV, TXT, CIF or spectrum image), ask **one specific question** —
*find the peaks, identify the functional groups, identify the compound,
match against the reference database, explain the structure, estimate purity* — and get only that answer, with a
labelled graph, a results table, and an optional 1–2 page PDF report you
choose to download.

🌐 **Live demo:** https://shahabk10.github.io/nexora-ai/spectra/
(mirror: https://nexora-ai-2kj.pages.dev/spectra/)

## Why this is not just another chatbot

General chatbots (ChatGPT, Gemini, Claude) *describe* spectra from text.
SpectraAI Analytics **measures** them:

- A **trained ML model per modality** (IR / ¹H / ¹³C / XRD) classifies
  peak-pattern features — it does not guess from a prompt.
- **Real signal processing**: baseline correction, Savitzky–Golay smoothing,
  prominence-based peak detection (`scipy.find_peaks`), then band assignment
  against a chemistry library (C=O stretch, N–H doublet, Ar–H, (311) plane…).
- **Question-specific answers**: ask for peaks only, get peaks only — no
  unwanted full identification report.
- **Private by design**: analysis runs locally in the browser / on your
  machine; uploaded files never leave the device.
- **Measured accuracy**, reported honestly (below), not marketing claims.

## Measured results

### Trained model v3 — held-out accuracy (real measured spectra)

Trained on real public data: NIST Chemistry WebBook IR, NMRShiftDB2 experimental
¹H/¹³C shifts, and opXRD experimental powder XRD (CC BY 4.0). Held-out spectra
were never used in training; augmentation was training-only.

| Modality | Real held-out accuracy | Classes |
|---|---|---|
| IR | **81.8%** (101 spectra, 22 held out) | primary amide, ketone, ester, alcohol, carboxylic acid, amine, nitrile, aromatic |
| ¹H NMR | **36.4%** (2,298 spectra, 572 held out) | primary amide, ester, alcohol, ketone, carboxylic acid, amine, aromatic |
| ¹³C NMR | **68.7%** (2,156 spectra, 536 held out) | primary amide, ester, ketone, alcohol, carboxylic acid, aromatic |
| XRD | **37.4%** (796 patterns, 198 held out) | cubic, tetragonal, hexagonal, orthorhombic, monoclinic, trigonal/triclinic crystal systems |

These are honest real-data screening numbers, not synthetic-demo numbers.
Functional-group / crystal-system ID from peaks alone is hard on complex real
samples; confirm with a second technique.

### Older synthetic-template model v2 — held-out accuracy (synthetic spectra only)

These numbers are from the earlier synthetic-template model and are **not**
real-lab accuracy; the v3 real-data numbers above supersede them.

| Modality | Synthetic held-out accuracy | Classes |
|---|---|---|
| IR | **98.8%** | primary amide, ketone, ester, alcohol, carboxylic acid, amine, nitrile, aromatic |
| ¹H NMR | **98.1%** | primary amide, ester, alcohol, ketone, carboxylic acid, amine, aromatic |
| ¹³C NMR | **98.1%** | primary amide, ester, ketone, alcohol, carboxylic acid, aromatic |
| XRD | **99.6%** | cubic oxide, layered hydroxide, FCC metal, tetragonal oxide, hexagonal, monoclinic oxide |

Full report: [`model/training-report.json`](model/training-report.json) ·
Weights: [`model/model.json`](model/model.json)

### Pipeline demo — real run (`python3 demo.py`)

| Spectrum | Unknown sample | AI prediction | Confidence | Time* |
|---|---|---|---|---|
| NMR | Aromatic ester-like | Aromatic ester-like ✅ | 100% | 0.66 s |
| IR | Ketone-like | Ketone-like ✅ | 93.7% | 1.13 s |
| XRD | Cubic oxide-like | Cubic oxide-like ✅ | 100% | 0.95 s |

\* Including training. Peak-detection precision/recall **1.0 / 1.0** on all
three unknowns; manual peak picking typically takes ~20–40 minutes per
spectrum (estimate) — the same analysis, faster and more consistent.

## How it works

```
Spectrum file (PDF / PPTX / CSV / TXT / CIF / image) + your specific question
      │
      ▼
Parse ──────────────── extract numeric spectrum data
      │
      ▼
Baseline correction ── rolling minimum + Savitzky–Golay smoothing
      │
      ▼
Peak detection ─────── scipy find_peaks (prominence based)
      │
      ▼
Peak assignment ────── nearest library band (C=O, N–H, Ar–H, (311), …)
      │
      ▼
Trained ML model ───── softmax classifier over peak-pattern features
      │
      ▼
Answer ─────────────── only what you asked: graph + table
                       + optional 1–2 page PDF download
```

## Train it yourself (free GPU)

Open [`notebooks/train_spectra_colab.ipynb`](notebooks/train_spectra_colab.ipynb)
in Google Colab, set **Runtime → Change runtime type → T4 GPU**, and run all
cells. The notebook regenerates the training data, retrains every modality
model and writes fresh weights + a training report.

## Run locally

```bash
pip install -r requirements.txt
python3 demo.py                 # end-to-end demo: table + graphs + report.json
python3 tests/test_spectra.py   # test suite
python3 examples/analyse_one.py # analyse a single sample spectrum
```

Or open `index.html` in a browser — no install, no server. Sample data:
`examples/sample-nmr.csv`, `examples/sample-ir.csv`, `examples/sample-xrd.csv`.

### Web frontend (SpectraAI Analytics)

A single page (trained model weights embedded): colourful gradient UI with a
card per modality (IR / ¹H / ¹³C / XRD), drag-and-drop **PDF / PPTX / CSV /
TXT / CIF / spectrum-image** upload or pasted peak data, question chips
(peaks only · functional groups · compound ID · database match · structure ·
purity · assignments) so you get **only the answer you asked for**, a labelled
canvas spectrum graph, results tables with intensity bars, confidence bars, a
purity gauge, written-peak text / copy-summary / peaks-CSV export, and an
**optional** clean 1–2 page PDF report (print) — offered after each analysis,
never forced. Compound identification uses the reference database
search-match whenever it matches strongly (always for written document peaks,
whose heights are unknown/equal) and the trained ML model otherwise. Analysis
runs locally in the browser and files are never uploaded; only the PDF.js /
OCR engines load once from a CDN for PDF/image reading.

## Project structure

```
ai-spectra-assistant/
├── index.html                     # shareable web frontend (SpectraAI Analytics)
├── web/index.html                 # same frontend, web/ copy (kept identical)
├── demo.py                        # end-to-end demo + benchmark
├── make_video.py                  # demo-video builder from real results
├── src/spectra_assistant/
│   ├── generator.py               # synthetic NMR/IR/XRD + ground truth
│   ├── analysis.py                # baseline, peaks, assignment, classifier
│   └── model_v2.py                # older synthetic-template softmax models
├── src/train_real_data.py         # v3 real-data training (NIST/NMRShiftDB2/opXRD)
├── model/
│   ├── model.json                 # trained weights
│   └── training-report.json       # held-out accuracy per modality
├── notebooks/
│   └── train_spectra_colab.ipynb  # free-GPU (Colab) training notebook
├── examples/                      # sample spectra + single-spectrum script
├── results/report.json            # metrics from a real demo run
├── docs/how-it-works.md
└── tests/test_spectra.py
```

## Honesty note

The **web model (v3)** is trained on real measured public spectra (NIST IR,
NMRShiftDB2 NMR, opXRD XRD) with the held-out accuracies reported above —
screening numbers, not expert confirmation. Compound identification is
database-search-match-first when a reference matches strongly, because ML
alone can misidentify some patterns (e.g. benzamide-like ¹H/¹³C, written
document peak ranges); a known-answer file (name + analysis in the file) is
not a blind test — test on unknown raw spectra with no answer in the file.
The **Python demo pipeline** (`demo.py`, `generator.py`) still uses physically
shaped synthetic spectra with known ground truth to measure peak detection;
its synthetic accuracy is not a real-lab claim. Treat all outputs as a
research aid and confirm identification with a second technique.

## Author

**Shahab Ullah Khattak** — AI Engineer, Founder of Nexora AI, Islamabad, Pakistan.
GitHub: [@shahabk10](https://github.com/shahabk10)

## License

See [LICENSE](LICENSE).
