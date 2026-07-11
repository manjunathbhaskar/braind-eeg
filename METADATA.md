# BrainID — Project Metadata

## Positioning

**BrainID is the identity layer for human intelligence.**

Inheritance AI (inheritance.ai) is building the intelligence layer for physical AI —
converting recorded human behaviour into machine-readable training data so robots
can learn from billions of hours of human activity.

That creates an immediate question: *whose* intelligence is being encoded?

If a robot or AI system learns from a human's movements, decisions, and behaviours,
there needs to be a cryptographic guarantee that the data is attributed to the right person —
and that the person consented at the moment of capture, not just in a terms-of-service
checkbox they clicked years ago.

BrainID is that guarantee.

---

## The Stack

| Layer | What it does | Technology |
|---|---|---|
| **Capture** | EEG headset reads live brain signal | Unicorn Hybrid Black, 250 Hz |
| **Denoise** | CEEMDAN separates brain signal from muscle/drift noise | IMF decomposition |
| **Identify** | 63-feature neural fingerprint — alpha peak, spectral shape, motor ERD | CatBoost / feature vault |
| **Commit** | Brain vector hashed into Pedersen commitment | g^s · h^r mod p |
| **Prove** | ZK Sigma protocol proves identity without revealing brain data | Fiat-Shamir / Schnorr |
| **Verify** | Server checks proof, never sees raw brain data | Public commitment only |
| **Intent** | Motor BCI layer detects action intent before movement | CatBoost, 94% accuracy |
| **Knowledge** | P300 layer verifies what the person knows | Visual stimulus + Pz response |

---

## The Inheritance AI Connection

Inheritance AI's tagline: *"Human intelligence, carried forward."*

The problem they solve: making human behaviour in video interpretable to machines
so physical AI can learn from it at scale.

The problem BrainID solves: ensuring that when human intelligence is carried forward
into a machine, there is an unforgeable cryptographic proof of *who* that human was —
verified not from a face or a password, but from the live electrical state of their brain.

**Use case:** A human operator trains a robot by demonstration. Their EEG is recorded
alongside the movement data. BrainID commits to the operator's neural identity at the
moment of capture. The robot's training dataset now carries a cryptographic attestation —
not just "a human did this" but "this specific, verified human did this, and we can prove it
without storing their biometric."

This matters for:
- Liability (whose intelligence taught the robot to do that?)
- Consent (was the right person present at capture time?)
- Quality (expert vs novice — verified by neural signature, not self-report)
- Deepfake resistance (video of a person can be faked; live EEG cannot)

---

## Why Pedersen Commitment

BrainID (chrisbitter/brain_id) stores a biometric template directly.
If their database is breached, every enrolled user is permanently compromised —
you cannot change your brainwaves the way you change a password.

Pedersen commitment changes the security model entirely:

- The commitment C = g^s · h^r mod p is stored publicly
- s is derived from the brain vector, r is a random blinding factor
- C is computationally indistinguishable from a random group element
- The ZK proof lets the user prove they know the opening of C
  without revealing s (the brain signature) to anyone

**A breach of the commitment store gives an attacker a list of elliptic curve points
that reveal nothing. There is no biometric to steal.**

---

## Key Numbers

| Metric | Value |
|---|---|
| Channels | 8 (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8) |
| Sample rate | 250 Hz |
| Identity features | 63 |
| Genuine acceptance | 100% (score 0.80 vs threshold 0.75) |
| Impostor rejection | 100% (3 attack types) |
| Motor BCI accuracy | 94% |
| Motor BCI precision | 100% |
| Proof size | ~800 bytes |
| Brain data sent to server | 0 bytes |

---

## Open Milestones

1. Multi-subject validation (currently single subject, sub-01)
2. Cross-day stability study (currently 3 runs same day)
3. Bulletproof range proof replacing the tolerance check (full ZK)
4. P300 knowledge verification layer
5. Consumer headset port (Muse, Neurosity Crown)
6. Inheritance AI integration — neural identity attestation for robot training data
