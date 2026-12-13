# Atacuri adversariale și apărări pentru diagnosticul pe radiografii

Proiect de grup, **AI III** (BIOSINF, ETTI, POLITEHNICA București), toamna 2026.
Echipa: Paul Munteanu, Ionela-Miruna Nazîru.

**Configurația:** Medical Image Diagnosis (PneumoniaMNIST) · atacuri **FGSM, PGD, DeepFool** · apărări **Adversarial Training, Input Quantization, Defensive Distillation**.

Toate atacurile și apărările sunt scrise de la zero în PyTorch, folosind doar `torch.autograd`. Biblioteca `torchattacks` e folosită **numai** în `compare_official.py`, pentru comparația cu implementările oficiale.

---

## Rezultate pe scurt

Setul de test PneumoniaMNIST (624 de radiografii, 64×64). Atacuri white-box, buget L∞ ε = 4/255 pentru FGSM și PGD-20.

| Model | Curat | FGSM | PGD | PGD adaptiv | DeepFool: mediana ‖δ‖₂ |
|---|---|---|---|---|---|
| Baseline | 87,8% | 19,4% | **0,0%** | – | 0,26 |
| Adversarial training | 84,8% | 74,7% | **73,9%** | – | **2,16** |
| Input quantization | 85,6% | 85,6% | 86,2% | **36,4%** (BPDA) | 0,73 (BPDA) |
| Defensive distillation | 86,1% | 67,5% | 65,2% | **0,2%** (logits / T) | 0,35 |

Ce reiese de aici:

1. **Baseline-ul e foarte fragil.** O schimbare de 4 nivele de gri din 255, invizibilă cu ochiul liber, duce acuratețea de la 87,8% la 0%. DeepFool îl păcălește cu o perturbație medie ‖δ‖₂ ≈ 0,26.
2. **Adversarial training e singura apărare reală.** Pierde 3 puncte de acuratețe curată, dar păstrează 73,9% sub PGD. DeepFool are nevoie de o perturbație de ~8 ori mai mare ca să-l păcălească.
3. **Input quantization și defensive distillation par robuste doar împotriva atacului naiv.** Explicația e **gradient masking**:
   - `torch.round` are gradient zero, deci gradientul e exact 0 pe **100%** din imagini. Cu BPDA (straight-through) atacul revine: 36,4% la ε = 4/255 și 2,1% la ε = 8/255.
   - Distilarea la T = 100 saturează softmax-ul: gradientul e exact 0 pe **65,2%** din imagini, adică exact cele 65,2% care „rezistă” la PGD. Dacă atacăm logits / T, acuratețea scade la 0,2%. DeepFool lucrează direct pe logits, așa că păcălește modelul distilat fără nicio adaptare.

După rulare, toate cifrele apar în `results/results_tables.md`.

## Comparația cu implementările oficiale (torchattacks)

Pe același model (baseline) și cu aceleași setări:

| Atac | Acuratețe (noi) | Acuratețe (torchattacks) | Diferența maximă pe pixel | Timp (noi) | Timp (torchattacks) |
|---|---|---|---|---|---|
| FGSM | 19,4% | 19,4% | 0 | 0,19 s | 0,15 s |
| PGD (fără random start) | 0,0% | 0,0% | 0 | 2,93 s | 2,92 s |
| DeepFool | 0,0% | 0,2% | 0,22/255 | **1,49 s** | 17,40 s |

- FGSM și PGD dau **exact aceleași imagini** ca torchattacks.
- La DeepFool, mediana ‖δ‖₂ e identică (0,2566) și 99,8% din predicții coincid. Implementarea noastră e de ~12 ori mai rapidă, pentru că procesează tot batch-ul deodată, nu imagine cu imagine.
- Am atacat și modelele apărate cu `torchattacks.PGD`. Rezultatele sunt identice cu ale noastre pe toate cele 6 variante, deci concluziile despre apărări nu depind de codul nostru de atac.

După rulare, detaliile apar în `results/official_comparison.md`.

---

## Instalare

Am testat cu Python 3.12, PyTorch 2.7 (CUDA 11.8) și o placă GTX 1660 SUPER. Merge și pe CPU, dar mai încet.

```bash
pip install torch numpy medmnist torchattacks
```

`torchattacks` e folosit doar în `compare_official.py`, pentru comparația cu implementările oficiale.

La prima rulare, setul de date (`pneumoniamnist_64.npz`, ~20 MB) se descarcă automat în `data/`.

## Rulare

```bash
python train.py              # antrenează modelele             (~5–7 min pe GPU)
python evaluate.py           # toate atacurile pe toate modelele (~3,5 min)
python compare_official.py   # comparația cu torchattacks        (~1 min)
```

Rulează întâi `train.py`: el creează `checkpoints/`, de care au nevoie toate celelalte scripturi. Rezultatele se scriu în `results/`.

## Structura

```
src/
  data.py        încărcarea PneumoniaMNIST (pixeli în [0, 1])
  model.py       CNN-ul (3 blocuri conv, ~290k parametri) + wrapper-ele QuantizedInput și ScaledLogits
  attacks.py     FGSM, PGD, DeepFool (de la zero)
  defenses.py    bucla de antrenare, adversarial training, distilarea
  common.py      hiperparametri, încărcarea checkpoint-urilor
train.py               pasul 1: antrenare
evaluate.py            pasul 2: evaluare -> results/results.json, results/results_tables.md
compare_official.py    pasul 3: comparația cu torchattacks
prezentare_IA3_proiect.pdf   slide-urile prezentării
```

Folderele `data/`, `checkpoints/` și `results/` se creează la rulare.

## Metode

**Date și model.** PneumoniaMNIST (MedMNIST v3) conține radiografii pediatrice la 64×64, cu 4708 imagini de antrenare, 524 de validare și 624 de test, împărțite în două clase: normal și pneumonie. Clasificatorul e un CNN mic, cu blocurile conv 32–64–128, BatchNorm, global average pooling și dropout. Normalizarea e făcută în interiorul modelului, astfel încât atacurile lucrează direct pe pixeli din [0, 1]. Antrenarea: Adam (lr 1e-3, weight decay 1e-4), cosine schedule, 15 epoci, cu păstrarea epocii cu cea mai bună acuratețe pe validare.

### Atacuri (`src/attacks.py`)

| Atac | Ce face | Setări |
|---|---|---|
| **FGSM** (Goodfellow et al., 2015) | un pas: `x + ε·sign(∇ₓL)` | ε ∈ {0,5; 1; 2; 3; 4; 6; 8}/255 |
| **PGD** (Madry et al., 2018) | FGSM iterat cu pas α, cu proiecție pe bila L∞ și pe [0, 1], plus random start | 20 de pași, α = 2,5·ε/20 |
| **DeepFool** (Moosavi-Dezfooli et al., 2016) | liniarizează rețeaua și sare la cea mai apropiată frontieră de decizie; caută perturbația L2 minimă | max. 50 de iterații, overshoot 0,02 |

DeepFool e vectorizat. În modul `eval` imaginile dintr-un batch sunt independente, așa că gradientul sumei unui logit dă, într-un singur pas înapoi, gradientul fiecărei imagini.

### Apărări

| Apărare | Implementare | Setări |
|---|---|---|
| **Adversarial training** | `L = ½·CE(f(x), y) + ½·CE(f(x_PGD), y)`, cu exemplele PGD generate la fiecare batch de PGD-ul nostru | PGD-7, ε = 4/255 |
| **Input quantization** (Xu et al., 2018) | fiecare pixel e rotunjit la L nivele: `round(x·(L−1))/(L−1)`; CNN-ul e antrenat pe imagini cuantizate | L = 8 (3 biți) |
| **Defensive distillation** (Papernot et al., 2016) | un profesor antrenat cu `softmax(z/T)`, apoi un student antrenat pe etichetele moi ale profesorului la aceeași T; la test se folosește T = 1 | T = 100 |

### Atacuri adaptive

O apărare trebuie testată și cu un atac care știe cum funcționează ea (Athalye et al., 2018):

- **BPDA** pentru quantization: la forward imaginea e cuantizată, iar la backward cuantizarea e tratată ca identitate (`x + (q(x) − x).detach()`).
- **logits / T** pentru distilare: atacăm logits împărțiți la T, ceea ce dezumflă softmax-ul saturat. Predicția rămâne aceeași, dar gradientul nu mai e zero.

## Limitări

- PneumoniaMNIST e mic (64×64), iar acuratețea pe validare (~97%) e mult peste cea pe test (~86–88%). Rezultatele ilustrează fenomenele, nu performanța clinică.
- Am evaluat doar atacuri white-box. Pentru quantization am testat și un atac prin transfer (exemple PGD făcute pe baseline): 71,0% la ε = 4/255.
- Adversarial training e făcut la un singur ε (4/255). La ε = 8/255 acuratețea lui scade la 61,9%.
- Toate rezultatele vin dintr-o singură rulare (seed 0). Antrenarea pe GPU nu e perfect deterministă, așa că o nouă rulare dă acuratețe ușor diferite: de ordinul 1–2 puncte (la o a doua antrenare, baseline-ul a avut 89,3% în loc de 87,8%).

## Referințe

1. J. Yang et al. *MedMNIST v2: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification.* Scientific Data, 2023.
2. A. Athalye, N. Carlini, D. Wagner. *Obfuscated Gradients Give a False Sense of Security.* ICML 2018.
3. I. Goodfellow, J. Shlens, C. Szegedy. *Explaining and Harnessing Adversarial Examples.* ICLR 2015.
4. A. Madry et al. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR 2018.
5. S.-M. Moosavi-Dezfooli, A. Fawzi, P. Frossard. *DeepFool: A Simple and Accurate Method to Fool Deep Neural Networks.* CVPR 2016.
6. H. Kim. *Torchattacks: A PyTorch Repository for Adversarial Attacks.* arXiv:2010.01950, 2020.
7. W. Xu, D. Evans, Y. Qi. *Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks.* NDSS 2018.
8. N. Papernot et al. *Distillation as a Defense to Adversarial Perturbations Against Deep Neural Networks.* IEEE S&P 2016.
9. N. Carlini, D. Wagner. *Defensive Distillation is Not Robust to Adversarial Examples.* arXiv:1607.04311, 2016.
