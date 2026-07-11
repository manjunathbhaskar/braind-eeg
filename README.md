# BrainID — Neural Identity, Motor BCI & Cryptographic Memory Tagging

Built on top of the ZEISS HackXplore EEG Hackathon dataset using a Unicorn Hybrid Black 8-channel EEG headset at 250 Hz.

---

## What Is This

BrainID is a three-layer EEG system that does things no conventional biometric can:

| Layer | What it does | Result |
|---|---|---|
| **Motor BCI** | Predicts spacebar presses before the finger moves | 94% accuracy, 100% precision |
| **Identity Vault** | Authenticates a person from their brainwave fingerprint | 0 bytes of brain data on any server |
| **Neural Memory Layer** | Tags digital assets with real subconscious brain reactions | Cryptographically signed metadata |

---

## Why This Matters

Your face can be photographed. Your fingerprint can be lifted. Your voice can be cloned.
Your brainwaves cannot. They originate inside the skull, require you to be physically present and alive, and cannot be replayed from a static recording.

BrainID takes this further: even if someone steals the authentication database, they get nothing. The server never stores your brain data — only a cryptographic commitment that is indistinguishable from a random number.

---

## System Architecture

```
Raw EEG (8ch, 250Hz)
        │
        ▼
┌─────────────────┐
│  CEEMDAN        │  Decompose into IMFs → discard muscle (>40Hz) + drift (<1Hz)
│  Denoising      │  Reconstruct clean μV neural signal
└────────┬────────┘
         │
         ├──────────────────────────────────────┐
         ▼                                      ▼
┌─────────────────┐                 ┌──────────────────────┐
│  Motor BCI      │                 │  Identity Vault      │
│  50 features    │                 │  63 features         │
│  CatBoost       │                 │  Pedersen Commitment │
│  94% accuracy   │                 │  Schnorr ZKP         │
└─────────────────┘                 └──────────┬───────────┘
                                               ▼
                                    ┌──────────────────────┐
                                    │  Neural Memory Layer │
                                    │  Asset significance  │
                                    │  scoring + signing   │
                                    └──────────────────────┘
```

---

## Dataset

**Unicorn Hybrid Black** — 8 channels (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8), 250 Hz
**Subject:** sub-01 playing Canabalt (single spacebar-press game)

| Run | Duration | Presses | Used for |
|---|---|---|---|
| 005 | 13.3 min | 606 | BCI training + identity enrolment (session 1) |
| 007 | 8.5 min | 409 | BCI training + identity enrolment (session 2) |
| 009 | 4.8 min | 189 | Identity verification hold-out |
| 003 | — | — | Excluded (timestamp misalignment) |

> Dataset not included due to size. Place CSVs at `data/datasets_new/csv/sub-01/`.

---

## Layer 1 — Motor BCI

### The Key Insight

The brain's motor preparation signal (Bereitschaftspotential) fires **500–1,500 ms before** voluntary movement. Epochs must **end at** the press index — not contain it.

| Epoch alignment | Accuracy |
|---|---|
| Window containing the press | 53% |
| Window ending at the press | **94%** |

### Feature Set (50 features)

- Band power in δ, θ, α, β, γ across motor channels (Fz, C3, Cz, C4) → 20
- Hjorth activity, mobility, complexity per channel → 12
- Zero-crossing rate per channel → 4
- Inter-channel covariance upper triangle → 6
- Theta/alpha ratio per channel (θ rises + α drops before movement) → 8

### Model

CatBoost — 300 trees, depth 5, learning rate 0.1.
Top feature: **Hjorth activity on C4** (right motor cortex, 29%) — found without any channel weighting.
Output gated at threshold 0.85 with 1.2 s cooldown → false positives reduced by **92%**.

### Results

| Metric | Value |
|---|---|
| Test accuracy | 94% |
| Cross-validation accuracy | 91% |
| Precision | 100% |
| Recall | 87.5% |
| False positive reduction | 92% |
| Inference latency | <1 ms |

---

## Layer 2 — Identity Vault

### Neural Fingerprint (63 features)

| Feature group | What makes it person-stable | Count |
|---|---|---|
| Alpha peak frequency | Thalamo-cortical anatomy, stable ±0.5 Hz for years | 8 |
| Spectral fingerprint | Relative band powers across all 8 channels | 40 |
| Hjorth complexity | Neural firing texture per channel | 8 |
| Motor ERD depth | Beta desync at C3, Cz, C4 during movement | 3 |
| Alpha laterality | Left vs right alpha asymmetry | 1 |
| Inter-channel coherence | White-matter connectivity between motor channels | 3 |

### Pedersen Commitment

Most EEG biometric systems store a template. A database breach permanently compromises every enrolled user — you cannot change your brainwaves.

BrainID stores only a **Pedersen commitment** over a 2048-bit safe prime (RFC 3526 Group 14):

```
C = g^s · h^r  mod p
```

- `s` — scalar derived from the brain vector
- `r` — random blinding factor, held only by the user
- `C` — computationally indistinguishable from a random group element

**A breach of the server reveals nothing. There is no biometric to steal.**

### Schnorr Zero-Knowledge Proof (Fiat-Shamir)

The user's device proves knowledge of `(s, r)` without transmitting either:

```
1. Prover   → R = g^k1 · h^k2             (random nonces k1, k2)
2. Challenge: e = H(C, R, g, h, p)
3. Prover   → z1 = k1 + e·s,  z2 = k2 + e·r
4. Verifier:  g^z1 · h^z2  ==  R · C^e  mod p
```

**Proof size: ~1,410 bytes. Brain data transmitted to server: 0 bytes.**

### Verification Results

| Test | Score | Result |
|---|---|---|
| Real sub-01 run-009 (hold-out session) | 0.797 | Authenticated |
| White noise at realistic EEG amplitude | 0.178 | Rejected |
| Frequency-shifted replay (+2.5 Hz) | 0.422 | Rejected |
| AI-generated synthetic pink-noise EEG | 0.577 | Rejected |

Threshold: 0.75. Security margin: **0.22** between weakest genuine score and strongest attack.

---

## Layer 3 — Neural Memory Layer

When a person reviews a digital asset, the headset reads their subconscious reaction. The brain cannot fake this. Self-report cannot access it.

### Metrics per 5-second EEG window

| Metric | Neural source | What it captures |
|---|---|---|
| Engagement | θ/α ratio at Fz | Active memory recall intensity |
| Cognitive load | Hjorth activity at Fz | Mental effort |
| Valence | α asymmetry C3 vs C4 | Positive / negative emotional bias |
| Memory spike | θ power at Cz | Hippocampal retrieval activity |
| Significance | Weighted composite | Overall neural importance 0–1 |

### Sample Output — Legacy Assets Ranked by Neural Significance

| Rank | Asset | Significance |
|---|---|---|
| 1 | Childhood home photo | 0.572 |
| 2 | University graduation video | 0.549 |
| 3 | Wedding video clip | 0.530 |
| 4 | Family holiday 2005 | 0.512 |
| 5 | Old journal entry | 0.500 |

Every tag is Pedersen-signed by the brain that produced it. It cannot be fabricated, attributed to the wrong person, or generated by AI after the fact.

---

## Project Structure

```
.
├── preprocessing/
│   └── ceemdan.py              # CEEMDAN signal denoising
├── features/
│   ├── features.py             # Feature extraction (50 / 63 features)
│   └── feature_extractor.py   # Unified extractor class
├── train/
│   ├── train_catboost.py       # Motor BCI training
│   ├── dataset.py              # Epoch builder
│   └── dataset_epochs.py       # Pre-press epoch alignment
├── inference/
│   ├── catboost_trigger.py     # Live BCI trigger via LSL
│   ├── theta_trigger.py        # Threshold-based fallback
│   └── gru_trigger.py          # GRU-based trigger (experimental)
├── identity/
│   ├── eeg_identity.py         # 63-feature fingerprint + EEGIdentityVault
│   ├── commitment.py           # Pedersen commitment + Schnorr ZKP
│   ├── demo_auth.py            # Authentication demo (genuine + 3 attacks)
│   └── demo_commitment.py      # Full cryptographic flow demo
├── inheritance/
│   └── memory_layer.py         # Neural asset tagging + significance ranking
├── plots/                      # Generated visualisations
├── checkpoints/                # Trained model weights
├── data/                       # EEG dataset (not tracked)
├── BrainID_Technical_Report.pdf
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/<your-username>/braind-eeg.git
cd braind-eeg

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## Running the Demos

```bash
# Identity authentication — genuine user + 3 attack scenarios
python -m identity.demo_auth

# Full cryptographic flow — Pedersen commitment + ZKP
python -m identity.demo_commitment

# Neural memory layer — rank assets by brain significance
python -m inheritance.memory_layer

# Train the motor BCI classifier
python -m train.train_catboost
```

---

## Results at a Glance

| Metric | Value |
|---|---|
| BCI test accuracy | 94% |
| BCI precision | 100% |
| Identity features | 63 |
| Attacks rejected | 3 / 3 |
| Brain data sent to server | 0 bytes |
| ZKP proof size | ~1,410 bytes |
| Security margin (genuine vs best attack) | 0.22 |

---

## Headset

**Unicorn Hybrid Black** by g.tec
8 active EEG channels — Fz, C3, Cz, C4, Pz, PO7, Oz, PO8
250 Hz | Bluetooth | Active electrodes

For real-time use, connect via Lab Streaming Layer (LSL) and point `inference/catboost_trigger.py` at the incoming stream.

---

## Author

**Manjunath Bhaskar**
Masters student — built at ZEISS HackXplore EEG Hackathon
