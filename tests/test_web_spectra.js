/* Thorough tests for the web frontend (index.html / web/index.html).
   Run: node tests/test_web_spectra.js */
const fs = require('fs'), path = require('path');
const root = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'web/index.html'), 'utf8');
const rootHtml = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
let src = html.match(/<script>([\s\S]*)<\/script><\/body>/)[1];
global.document = { getElementById: () => null, querySelectorAll: () => [], createElement: () => ({}) };
global.window = {};
src += `;global.__api={MODEL,SAMPLES,intent,detectMod,parseNumbers,docPeaks,predict,identify,assignments,groups,purity,databaseMatch,writtenPeaks,answerHTML,summaryText,parseCIF,simulateCIF,matchScore,setLast:v=>{last=v},setMod:v=>{selectedMod=v}};`;
eval(src); const A = global.__api;
let pass = 0, fail = 0; const fails = [];
const t = (n, c, e = '') => { if (c) pass++; else { fail++; fails.push(n + ' ' + e); console.log('FAIL', n, e); } };
const eq = (n, a, b) => t(n, a === b, `got ${JSON.stringify(a)} want ${JSON.stringify(b)}`);
const strip = h => h.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();

t('root index.html identical to web/index.html', rootHtml === html);
t('no synthetic 98.8% claim in web app', !html.includes('98.8%'));

// intent routing
[['Only find the peaks','peaks'],['Which functional groups are present?','groups'],
 ['Identify the compound','compound'],['Explain the structure','structure'],
 ['Estimate purity','purity'],['Assign every peak','assign'],
 ['Match against the reference database','match']].forEach(([q,w]) => eq('intent ' + q, A.intent(q), w));

// modality detection
A.setMod('auto');
eq('detect IR', A.detectMod([[1000,1]], 'IR_analysis FTIR cm-1'), 'IR');
eq('detect XRD', A.detectMod([[30,1]], 'XRD powder diffraction 2theta'), 'XRD');
eq('detect 1H', A.detectMod([[7,1]], '1H NMR proton nmr'), '1H');
eq('detect 13C', A.detectMod([[128,1]], '13C NMR carbon-13'), '13C');

// document peaks: isotope labels / mass / page numbers are not peaks
let dp = A.docPeaks('1H NMR signals at 7.85 ppm, 7.50 ppm, 6.40 ppm', '1H');
eq('docPeaks 1H no isotope peak', JSON.stringify(dp.map(v => v[0])), JSON.stringify([6.4, 7.5, 7.85]));
dp = A.docPeaks('13C NMR shifts 168.0 ppm, 134.4 ppm, 128.2 ppm', '13C');
eq('docPeaks 13C no isotope peak', dp.length, 3);
dp = A.docPeaks('Report 2026 page 3 of 12, IR peak 1661 cm-1, 500 mg sample', 'IR');
eq('docPeaks no mg/page/year', JSON.stringify(dp.map(v => v[0])), JSON.stringify([1661]));

// IR amides teaching document: compound must be Primary amide, not Aromatic
const amideDoc = `IR SPECTRAL ANALYSIS OF AMIDES
C=O stretch 1680-1630 cm-1 Strong. N-H stretch 3300-3150 cm-1.
1 degree amide N-H bands ~3350 and 3180 cm-1. C-N stretch 1300-1000 cm-1.
N-H bend 1650-1550 cm-1. Aromatic C=C ~1600 and ~1500 cm-1.
Aromatic C-H ~3100 cm-1. Out-of-plane 900-690 cm-1.
Mono ~690 and 750 cm-1, meta ~690, 780, 880 cm-1, para 800-850 cm-1.`;
const dpeaks = A.docPeaks(amideDoc, 'IR');
const idDoc = A.identify('IR', dpeaks, true);
t('amides doc identify Primary amide', idDoc.pred[0][0].startsWith('Primary amide'), JSON.stringify(idDoc.pred[0]));
t('amides doc source database', idDoc.source === 'database');
const hDoc = A.answerHTML('compound', 'IR', dpeaks, idDoc.pred, A.assignments('IR', dpeaks),
  A.groups('IR', dpeaks), 50, null, { docMethod: 'PDF text layer', source: 'database', mlPred: idDoc.mlPred });
t('amides doc answer Primary amide + database score',
  strip(hDoc).includes('Primary amide') && strip(hDoc).includes('database match score'));
const hPur = A.answerHTML('purity', 'IR', dpeaks, idDoc.pred, A.assignments('IR', dpeaks),
  A.groups('IR', dpeaks), 50, null, { docMethod: 'PDF text layer', source: 'database', mlPred: idDoc.mlPred });
t('doc purity honestly not estimable', strip(hPur).includes('cannot be estimated'));

// every template identifies as itself (database-first hybrid)
for (const mod of ['IR', '1H', '13C'])
  for (const [name, bands] of Object.entries(A.MODEL[mod].templates)) {
    const pk = bands.map(b => [b[0], b[2]]);
    t(`identify self ${mod} ${name}`, A.identify(mod, pk, false).pred[0][0] === name,
      A.identify(mod, pk, false).pred[0][0]);
  }

// samples
t('IR sample Primary amide', A.identify('IR', A.SAMPLES.IR, false).pred[0][0].startsWith('Primary amide'));
t('1H sample Primary amide', A.identify('1H', A.SAMPLES['1H'], false).pred[0][0].startsWith('Primary amide'));
t('13C sample Primary amide', A.identify('13C', A.SAMPLES['13C'], false).pred[0][0].startsWith('Primary amide'));
t('XRD sample Magnetite', A.identify('XRD', A.SAMPLES.XRD, false).pred[0][0].includes('Magnetite'),
  JSON.stringify(A.identify('XRD', A.SAMPLES.XRD, false).pred[0]));
t('XRD assignments named', A.assignments('XRD', A.SAMPLES.XRD).every(a => a[2] !== 'unassigned'));
t('XRD purity sane', A.purity('XRD', A.SAMPLES.XRD, 'Magnetite (Fe3O4)') >= 80);

// XRD reference self-match
const zno = [[31.77,.57],[34.42,.44],[36.25,1],[47.54,.23],[56.60,.32],[62.86,.29]];
eq('DB ZnO', A.databaseMatch('XRD', zno)[0].name, 'Zincite (ZnO)');

// all answer types, all modalities: no undefined/NaN
for (const mod of ['IR', '1H', '13C', 'XRD'])
  for (const it of ['peaks','groups','compound','structure','purity','assign','match']) {
    const pk = A.SAMPLES[mod], idr = A.identify(mod, pk, false);
    const h = A.answerHTML(it, mod, pk, idr.pred, A.assignments(mod, pk), A.groups(mod, pk),
      A.purity(mod, pk, idr.pred[0][0]), null, { docMethod: '', source: idr.source, mlPred: idr.mlPred });
    t(`answer ${mod} ${it}`, h.length > 30 && !h.includes('undefined') && !h.includes('NaN'));
  }

// CIF ZnO simulation
const cif = `data_ZnO
_chemical_formula_sum 'O Zn'
_cell_length_a 3.249
_cell_length_b 3.249
_cell_length_c 5.205
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_symmetry_space_group_name_H-M 'P 63 m c'
loop_
_symmetry_equiv_pos_as_xyz
'x,y,z'
'-y,x-y,z'
'y-x,-x,z'
'x-y,x,z+1/2'
'y,x,z+1/2'
'-x,y-x,z+1/2'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Zn1 Zn 0.3333 0.6667 0.0 1.0
O1 O 0.3333 0.6667 0.3825 1.0
`;
const sim = A.simulateCIF(A.parseCIF(cif));
t('CIF ZnO peaks 31.8/34.4/36.3', [31.8, 34.4, 36.3].every(v => sim.peaks.some(p => Math.abs(p[0] - v) < 0.15)));
t('CIF ZnO match high', A.matchScore('XRD', zno, sim.peaks).score >= 70);

console.log(`\nPASS ${pass} FAIL ${fail}`);
if (fails.length) { console.log(fails.join('\n')); process.exit(1); }
console.log('All web tests passed.');
