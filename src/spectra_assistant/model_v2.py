"""SpectraAI Analytics v2 - trained ML (not a general chatbot).

A softmax-regression model per modality is trained on peak-pattern features
(binned peak positions/heights) generated from reference templates with
jitter, dropped peaks, spurious peaks and amplitude variation. Weights are
exported to model/model.json and embedded in the web frontend, so inference
runs locally in the browser on the user's own data.

Tasks: compound/phase identification. Functional groups, assignments,
structure fragments and purity are derived from the detected peaks with
transparent spectroscopic rules (labelled as such in the UI), because a
black-box guess for those would be less trustworthy than the rule a chemist
would apply. Purity is an estimate from unexplained peak intensity, never
an assay.
"""
from __future__ import annotations
import json
import numpy as np

# modality: (lo, hi, bins, jitter_sigma_in_x_units, unit)
MODALITIES = {
    "IR":   (400.0, 4000.0, 72, 14.0, "cm-1"),
    "1H":   (0.0, 12.0, 48, 0.06, "ppm"),
    "13C":  (0.0, 220.0, 44, 0.8, "ppm"),
    "XRD":  (5.0, 80.0, 50, 0.18, "deg 2theta"),
}

# Reference templates: class -> [(peak position, assignment, typical height)]
TEMPLATES = {
 "IR": {
  "Primary amide (benzamide-like)": [(3369,"N-H stretch (NH2 asym)",.9),(3177,"N-H stretch (NH2 sym)",.7),(3065,"aromatic C-H stretch",.3),(1661,"amide C=O stretch (Amide I)",1.),(1626,"N-H bend (Amide II)",.8),(1579,"aromatic C=C",.8),(1450,"aromatic C=C / C-H bend",.4),(1405,"C-N stretch",.7),(771,"mono-substituted benzene C-H oop",.6),(685,"mono-substituted benzene C-H oop",.5)],
  "Ketone": [(2950,"aliphatic C-H stretch",.6),(1715,"ketone C=O stretch",1.),(1360,"CH3 bend",.5),(1220,"C-C(=O)-C stretch",.5)],
  "Ester": [(2980,"aliphatic C-H stretch",.6),(1735,"ester C=O stretch",1.),(1240,"C-O stretch",.9),(1040,"C-O stretch",.7)],
  "Alcohol": [(3350,"O-H stretch (broad)",.9),(2950,"aliphatic C-H stretch",.6),(1450,"C-H bend",.4),(1050,"C-O stretch",.8)],
  "Carboxylic acid": [(3000,"O-H stretch (very broad)",.8),(1710,"acid C=O stretch",1.),(1410,"O-H bend",.5),(1280,"C-O stretch",.8),(930,"O-H oop bend",.5)],
  "Amine": [(3400,"N-H stretch",.7),(2920,"aliphatic C-H stretch",.6),(1600,"N-H bend",.6),(1120,"C-N stretch",.7)],
  "Nitrile": [(2950,"aliphatic C-H stretch",.6),(2240,"C≡N stretch",.9),(1450,"C-H bend",.4)],
  "Aromatic hydrocarbon": [(3030,"aromatic C-H stretch",.5),(1600,"aromatic C=C",.7),(1495,"aromatic C=C",.6),(750,"aromatic C-H oop",.8),(690,"aromatic C-H oop",.7)],
 },
 "1H": {
  "Primary amide (benzamide-like)": [(7.85,"ortho Ar-H (2H)",.7),(7.50,"meta/para Ar-H (3H)",1.),(6.40,"amide NH2 (2H, broad)",.7)],
  "Ester": [(4.10,"OCH2 quartet",.7),(2.05,"COCH3 singlet",1.),(1.25,"CH3 triplet",1.)],
  "Alcohol (ethanol-like)": [(3.65,"CH2 quartet",.7),(2.60,"OH singlet",.3),(1.20,"CH3 triplet",1.)],
  "Ketone (acetone-like)": [(2.10,"CO(CH3)2 singlet (6H)",1.)],
  "Carboxylic acid": [(11.50,"COOH proton",.3),(2.35,"CH2 next to C=O",.7),(1.60,"CH2",.7),(0.95,"CH3 triplet",1.)],
  "Amine": [(2.70,"CH2-N",.7),(1.40,"NH2 broad",.5),(1.30,"CH2",.7),(0.90,"CH3",1.)],
  "Aromatic hydrocarbon": [(7.30,"Ar-H (5H)",1.),(2.35,"Ar-CH3",1.)],
 },
 "13C": {
  "Primary amide (benzamide-like)": [(168.0,"amide carbonyl C=O",.5),(134.4,"ipso aromatic C",.5),(131.2,"para aromatic CH",.8),(128.2,"meta aromatic CH (2C)",1.),(127.6,"ortho aromatic CH (2C)",1.)],
  "Ester": [(171.0,"ester carbonyl",.5),(60.5,"OCH2",.8),(21.0,"COCH3",1.),(14.2,"CH3",.9)],
  "Ketone": [(206.0,"ketone carbonyl",.5),(30.0,"CO(CH3)2",1.)],
  "Alcohol (ethanol-like)": [(58.0,"CH2OH",.9),(18.0,"CH3",1.)],
  "Carboxylic acid": [(180.0,"acid carbonyl",.5),(34.0,"CH2",.8),(18.5,"CH2",.8),(13.5,"CH3",1.)],
  "Aromatic hydrocarbon": [(137.8,"ipso aromatic C",.5),(129.0,"aromatic CH",1.),(128.2,"aromatic CH",1.),(125.4,"para aromatic CH",.8),(21.3,"Ar-CH3",1.)],
 },
 "XRD": {
  "Cubic oxide (spinel-like)": [(30.2,"(220)",.6),(35.5,"(311)",1.),(43.1,"(400)",.5),(57.0,"(511)",.6),(62.6,"(440)",.7)],
  "Layered hydroxide": [(11.3,"(003)",1.),(22.7,"(006)",.6),(34.4,"(012)",.7),(60.1,"(110)",.5)],
  "FCC metal": [(38.1,"(111)",1.),(44.3,"(200)",.5),(64.4,"(220)",.3),(77.5,"(311)",.3)],
  "Tetragonal oxide (anatase-like)": [(25.3,"(101)",1.),(37.8,"(004)",.4),(48.0,"(200)",.5),(53.9,"(105)",.4),(55.1,"(211)",.4),(62.7,"(204)",.3)],
  "Hexagonal (wurtzite-like)": [(31.8,"(100)",.6),(34.4,"(002)",.5),(36.3,"(101)",1.),(47.5,"(102)",.3),(56.6,"(110)",.4),(62.9,"(103)",.3)],
  "Monoclinic oxide": [(24.5,"(-111)",.7),(28.2,"(111)",1.),(31.5,"(-211)",.4),(34.2,"(020)",.4),(49.3,"(220)",.3)],
 },
}

def featurize(modality, peaks):
    lo, hi, bins, _, _ = MODALITIES[modality]
    f = np.zeros(bins)
    for pos, h in peaks:
        if lo <= pos <= hi:
            b = min(bins-1, int((pos-lo)/(hi-lo)*bins))
            f[b] = max(f[b], min(float(h), 1.5))
            if b > 0: f[b-1] = max(f[b-1], min(float(h),1.5)*0.45)
            if b < bins-1: f[b+1] = max(f[b+1], min(float(h),1.5)*0.45)
    return f

def synth(modality, cls, rng):
    lo, hi, _, sig, _ = MODALITIES[modality]
    peaks = []
    for pos, _, h in TEMPLATES[modality][cls]:
        if rng.random() < 0.08:      # dropped peak
            continue
        peaks.append((pos + rng.normal(0, sig), h * rng.uniform(0.55, 1.15)))
    for _ in range(rng.integers(0, 3)):  # spurious / impurity peaks
        peaks.append((rng.uniform(lo, hi), rng.uniform(0.05, 0.30)))
    return peaks

def train(modality, per_class=700, epochs=260, lr=0.6, seed=11):
    rng = np.random.default_rng(seed)
    classes = list(TEMPLATES[modality])
    X, y = [], []
    for i, c in enumerate(classes):
        for _ in range(per_class):
            X.append(featurize(modality, synth(modality, c, rng))); y.append(i)
    X = np.array(X); y = np.array(y)
    W = np.zeros((X.shape[1], len(classes))); b = np.zeros(len(classes))
    Y = np.eye(len(classes))[y]
    for ep in range(epochs):
        z = X @ W + b; z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = (p - Y) / len(X)
        W -= lr * (X.T @ g + 1e-4 * W); b -= lr * g.sum(0)
    return classes, W, b

def evaluate(modality, classes, W, b, per_class=200, seed=999):
    rng = np.random.default_rng(seed); correct = total = 0; conf = {}
    for i, c in enumerate(classes):
        for _ in range(per_class):
            f = featurize(modality, synth(modality, c, rng))
            pred = classes[int(np.argmax(f @ W + b))]
            total += 1; correct += pred == c
            if pred != c: conf[f"{c} -> {pred}"] = conf.get(f"{c} -> {pred}", 0) + 1
    return correct/total, conf

def predict(modality, peaks, model):
    m = model[modality]; W = np.array(m["W"]); b = np.array(m["b"])
    z = featurize(modality, peaks) @ W + b; z -= z.max()
    p = np.exp(z); p /= p.sum()
    order = np.argsort(-p)
    return [(m["classes"][i], round(float(p[i])*100, 1)) for i in order]

def build_model():
    model, report = {}, {}
    for mod in MODALITIES:
        classes, W, b = train(mod)
        acc, conf = evaluate(mod, classes, W, b)
        model[mod] = {"classes": classes, "W": np.round(W,4).tolist(),
                      "b": np.round(b,4).tolist(),
                      "range": list(MODALITIES[mod][:3]), "unit": MODALITIES[mod][4],
                      "templates": {c: [[p,a,h] for p,a,h in v] for c,v in TEMPLATES[mod].items()}}
        report[mod] = {"heldout_accuracy": round(acc,4), "classes": classes,
                       "top_confusions": dict(sorted(conf.items(), key=lambda kv:-kv[1])[:5])}
        print(mod, "held-out accuracy", round(acc*100,2), "%", conf)
    return model, report

if __name__ == "__main__":
    model, report = build_model()
    import os
    os.makedirs("model", exist_ok=True)
    json.dump(model, open("model/model.json","w"))
    json.dump(report, open("model/training-report.json","w"), indent=2)
    print("wrote model/model.json", os.path.getsize("model/model.json"), "bytes")
