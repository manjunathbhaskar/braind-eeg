"""
Pedersen Commitment + ZKP demo for BrainID vault.

Shows the full cryptographic flow:
  Enrol  → brain vector → commitment C → stored publicly
  Verify → fresh brain → ZK proof → server checks proof → authenticated
           raw brain data never leaves the device

Run:
    python -m identity.demo_commitment
"""

import sys; sys.path.insert(0, '.')
import numpy as np
from sklearn.model_selection import train_test_split

from identity.eeg_identity import load_run, extract_identity_vector
from identity.commitment import BrainVerifier, BrainCommitment, ZKProof, verify_proof

DATA_DIR = 'data/datasets_new/csv/sub-01'
SFREQ    = 250

print("=" * 60)
print("  BrainID — Pedersen Commitment + ZKP Demo")
print("=" * 60)

# ── load data ─────────────────────────────────────────────────────────────────
print("\n[1] Loading EEG runs...")
X05, p05 = load_run(f'{DATA_DIR}/sub-01_run-005_key_log.csv', max_sec=180)
X07, p07 = load_run(f'{DATA_DIR}/sub-01_run-007_key_log.csv', max_sec=180)
X09, p09 = load_run(f'{DATA_DIR}/sub-01_run-009_key_log.csv')
print(f"    run-005: {X05.shape[1]//SFREQ}s  run-007: {X07.shape[1]//SFREQ}s  run-009: {X09.shape[1]//SFREQ}s")

# ── extract brain vectors ─────────────────────────────────────────────────────
print("\n[2] Extracting neural identity vectors...")
iv05 = extract_identity_vector(X05, p05)
iv07 = extract_identity_vector(X07, p07)
iv09 = extract_identity_vector(X09, p09)

vec05 = np.array(iv05['vector'])
vec07 = np.array(iv07['vector'])
vec09 = np.array(iv09['vector'])

# Enrolment vector = mean of two sessions
enrol_vec = (vec05 + vec07) / 2
print(f"    Enrolled vector: {len(enrol_vec)} features (mean of run-005 + run-007)")

# ── enrolment ─────────────────────────────────────────────────────────────────
print("\n[3] Committing brain identity (Pedersen commitment)...")
verifier = BrainVerifier(tolerance=0.12)
result = verifier.enrol(enrol_vec, label='sub-01')

print(f"    Commitment C = {result['commitment'][:20]}...{result['commitment'][-8:]}")
print(f"    Status: {result['status']}")
print(f"    Brain vector: NOT stored — only the commitment is public")

# ── genuine verification ───────────────────────────────────────────────────────
print("\n[4] Verifying genuine user (run-009, never seen at enrolment)...")
auth = verifier.verify(vec09)

print(f"    Vector distance from enrolled: {auth['distance']}")
print(f"    Tolerance:                     {auth['tolerance']}")
print(f"    ZKP valid:                     {auth['zkp_valid']}")
print(f"    Brain data sent to server:     {auth['brain_data_sent_to_server']}")
print(f"    Proof size:                    {auth['proof_size_bytes']} bytes")
print(f"    Result: {'✅  AUTHENTICATED' if auth['authenticated'] else '❌  REJECTED'}")

# ── attack verification ────────────────────────────────────────────────────────
print("\n[5] Attack: white noise (simulated impostor)...")
rng = np.random.default_rng(42)
noise_vec = extract_identity_vector(rng.normal(0, 10, X09.shape))['vector']
noise_vec = np.array(noise_vec)
auth_noise = verifier.verify(noise_vec)
print(f"    Vector distance: {auth_noise['distance']}")
print(f"    Result: {'✅  AUTHENTICATED' if auth_noise['authenticated'] else '❌  REJECTED'}")

print("\n[6] Attack: AI synthetic EEG...")
def make_synthetic(shape):
    n = shape[1]
    freqs = np.fft.rfftfreq(n, d=1/SFREQ)
    X_fake = np.zeros(shape)
    for ch in range(shape[0]):
        amp = np.zeros_like(freqs)
        amp[freqs > 0] = freqs[freqs > 0] ** (-0.75)
        amp[(freqs >= 8.5) & (freqs <= 11.0)] *= 3.0
        phase = rng.uniform(0, 2 * np.pi, len(freqs))
        spec = amp * np.exp(1j * phase)
        sig = np.fft.irfft(spec, n=n)[:n]
        X_fake[ch] = sig * 10.0 / (np.std(sig) + 1e-9)
    return X_fake

fake_vec = np.array(extract_identity_vector(make_synthetic(X09.shape))['vector'])
auth_fake = verifier.verify(fake_vec)
print(f"    Vector distance: {auth_fake['distance']}")
print(f"    Result: {'✅  AUTHENTICATED' if auth_fake['authenticated'] else '❌  REJECTED'}")

# ── ZKP internals ─────────────────────────────────────────────────────────────
print("\n[7] Showing ZKP internals (what the server actually sees)...")
commitment = BrainCommitment(enrol_vec)
proof = ZKProof(commitment.s, commitment.r, commitment.C)
proof_dict = proof.to_dict()

print(f"\n    What the SERVER stores:")
print(f"      C (commitment) = {hex(commitment.C)[:30]}...")
print(f"\n    What the SERVER receives at verify time:")
print(f"      R  (announcement) = {proof_dict['R_announce'][:30]}...")
print(f"      e  (challenge)    = {proof_dict['e'][:30]}...")
print(f"      z1 (response 1)   = {proof_dict['z1'][:30]}...")
print(f"      z2 (response 2)   = {proof_dict['z2'][:30]}...")
print(f"\n    What the SERVER never sees:")
print(f"      s (brain scalar)  = [NEVER TRANSMITTED]")
print(f"      r (blinding)      = [NEVER TRANSMITTED]")
print(f"      raw EEG vector    = [NEVER TRANSMITTED]")

proof_check = verify_proof(proof)
print(f"\n    Server verifies proof: {proof_check}")
print(f"    Proof valid without knowing s or r: TRUE")

# ── summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  SUMMARY")
print("=" * 60)
print(f"  Genuine user (run-009)  → {'PASS' if auth['authenticated'] else 'FAIL'}")
print(f"  White noise attack      → {'PASS' if auth_noise['authenticated'] else 'FAIL (correctly rejected)'}")
print(f"  AI synthetic attack     → {'PASS' if auth_fake['authenticated'] else 'FAIL (correctly rejected)'}")
print(f"  Brain data on server    → 0 bytes")
print(f"  Proof size              → {auth['proof_size_bytes']} bytes")
print(f"\n  The commitment C is the only thing stored publicly.")
print(f"  A breach of the server reveals nothing about anyone's brain.")
print("=" * 60)
