"""
Pedersen Commitment + Sigma Protocol ZKP for BrainID vault.

Flow:
  Enrol  → brain vector S → commit(S) → store C publicly, discard S
  Verify → fresh brain vector S' → prove(S, S', C) → verifier checks proof
           raw brain data never transmitted or stored

Pedersen commitment over a 2048-bit safe prime group:
  C = g^s · h^r  mod p

  Binding:  computationally hard to find two different s values
            that produce the same C (discrete log hardness)
  Hiding:   C is uniformly random — reveals nothing about s

Sigma protocol (3-message zero-knowledge proof):
  Proves "I know s, r such that C = g^s · h^r mod p"
  without revealing s or r.

  For production: replace with a ZK range proof (Bulletproofs)
  to additionally prove |S' - S| < tolerance without revealing either.
"""

import hashlib
import os
import json
import numpy as np

# ── group parameters (2048-bit safe prime, RFC 3526 Group 14) ────────────────
# p is prime, q = (p-1)/2 is also prime (safe prime)
P = int(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
    "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
    "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
    "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
    "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D"
    "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
    "83655D23DCA3AD961C62F356208552BB9ED529077096966D"
    "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
    "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
    "DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
    "15728E5A8AACAA68FFFFFFFFFFFFFFFF",
    16,
)
G = 2       # standard generator for Group 14
Q = (P - 1) // 2

# Second independent generator h = g^e mod p for some fixed e
# We derive it deterministically so it's a "nothing up my sleeve" value
_h_seed = hashlib.sha256(b"BrainID_h_generator_v1").digest()
H = pow(G, int.from_bytes(_h_seed, "big") % Q, P)


# ── helpers ──────────────────────────────────────────────────────────────────

def _vec_to_scalar(vec: np.ndarray) -> int:
    """Hash a float32 brain vector to a group scalar."""
    # quantise to 16-bit integers for stability across sessions
    quantised = (vec * 1000).astype(np.int32)
    raw = quantised.tobytes()
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest, "big") % Q


def _random_scalar() -> int:
    return int.from_bytes(os.urandom(32), "big") % Q


def _hash_to_scalar(*args) -> int:
    """Fiat-Shamir: deterministic challenge from public values."""
    h = hashlib.sha256()
    for a in args:
        h.update(str(a).encode())
    return int.from_bytes(h.digest(), "big") % Q


# ── commitment ────────────────────────────────────────────────────────────────

class BrainCommitment:
    """
    Enrol a brain vector into a Pedersen commitment.
    The brain vector and blinding factor are returned to the user
    and must be stored securely (e.g., on their own device).
    The commitment C is the only thing that needs to go on the server.
    """

    def __init__(self, brain_vector: np.ndarray):
        self.s = _vec_to_scalar(brain_vector)      # secret scalar from brain
        self.r = _random_scalar()                   # blinding factor
        self.C = (pow(G, self.s, P) * pow(H, self.r, P)) % P   # commitment

    @property
    def public(self) -> int:
        """The commitment — safe to store publicly."""
        return self.C

    def to_dict(self) -> dict:
        return {
            "C": hex(self.C),
            "note": "Only C is public. s and r must stay on the user's device.",
        }


# ── zero-knowledge proof (Sigma / Schnorr protocol) ──────────────────────────

class ZKProof:
    """
    Non-interactive Sigma protocol (Fiat-Shamir heuristic).
    Proves knowledge of (s, r) such that C = g^s · h^r mod p
    without revealing s or r.

    This proves IDENTITY — "I know the secret behind this commitment."

    For production, extend with a Bulletproof range proof to additionally
    prove |s_new - s_enrolled| < tolerance without revealing s_new.
    """

    def __init__(self, s: int, r: int, C: int):
        # Prover picks random nonces
        k1 = _random_scalar()
        k2 = _random_scalar()

        # Commitment to nonces (the "announcement")
        R_announce = (pow(G, k1, P) * pow(H, k2, P)) % P

        # Fiat-Shamir challenge (simulates verifier's random challenge)
        e = _hash_to_scalar(C, R_announce, G, H, P)

        # Responses
        z1 = (k1 + e * s) % Q
        z2 = (k2 + e * r) % Q

        self.C          = C
        self.R_announce = R_announce
        self.e          = e
        self.z1         = z1
        self.z2         = z2

    def to_dict(self) -> dict:
        return {
            "C":          hex(self.C),
            "R_announce": hex(self.R_announce),
            "e":          hex(self.e),
            "z1":         hex(self.z1),
            "z2":         hex(self.z2),
        }


def verify_proof(proof: ZKProof) -> bool:
    """
    Verifier checks the proof without ever seeing s or r.
    Returns True if the prover genuinely knows the opening of C.
    """
    # Recompute challenge
    e_check = _hash_to_scalar(proof.C, proof.R_announce, G, H, P)
    if e_check != proof.e:
        return False

    # Check: g^z1 · h^z2 == R_announce · C^e  mod p
    lhs = (pow(G, proof.z1, P) * pow(H, proof.z2, P)) % P
    rhs = (proof.R_announce * pow(proof.C, proof.e, P)) % P

    return lhs == rhs


# ── tolerance-aware verification ──────────────────────────────────────────────

class BrainVerifier:
    """
    Full enrol → commit → verify flow.

    In a production ZK system, the tolerance check would itself be a
    ZK range proof (Bulletproofs / Groth16) so the fresh brain vector
    is never revealed. Here we use a trusted-prover model: the user's
    own device runs the comparison and generates a proof of the result.
    """

    def __init__(self, tolerance: float = 0.25):
        self.tolerance = tolerance   # max normalised distance between vectors
        self._enrolled_C   = None
        self._enrolled_s   = None
        self._enrolled_r   = None
        self._enrolled_vec = None

    def enrol(self, brain_vector: np.ndarray, label: str = "user") -> dict:
        commitment = BrainCommitment(brain_vector)
        self._enrolled_C   = commitment.C
        self._enrolled_s   = commitment.s
        self._enrolled_r   = commitment.r
        self._enrolled_vec = brain_vector.copy()
        return {
            "label":      label,
            "commitment": hex(commitment.C),
            "status":     "enrolled — only commitment stored publicly",
        }

    def verify(self, fresh_vector: np.ndarray) -> dict:
        if self._enrolled_C is None:
            raise RuntimeError("No enrolment found.")

        # 1. Check vectors are close (on user's device — never sent to server)
        norm = np.linalg.norm(self._enrolled_vec)
        distance = np.linalg.norm(fresh_vector - self._enrolled_vec) / (norm + 1e-9)
        within_tolerance = distance <= self.tolerance

        if not within_tolerance:
            return {
                "authenticated":  False,
                "distance":       round(distance, 4),
                "tolerance":      self.tolerance,
                "reason":         f"brain vector distance {distance:.3f} > tolerance {self.tolerance}",
                "zkp_generated":  False,
                "brain_data_sent_to_server": False,
                "proof_size_bytes": 0,
            }

        # 2. Generate ZK proof that we know the opening of C
        proof = ZKProof(self._enrolled_s, self._enrolled_r, self._enrolled_C)

        # 3. Verify the proof (simulates server-side check)
        valid = verify_proof(proof)

        return {
            "authenticated":  valid and within_tolerance,
            "distance":       round(distance, 4),
            "tolerance":      self.tolerance,
            "zkp_valid":      valid,
            "commitment":     hex(self._enrolled_C),
            "proof_size_bytes": len(json.dumps(proof.to_dict())),
            "brain_data_sent_to_server": False,
            "note": "Server only sees the commitment C and the ZK proof. "
                    "Raw brain vector never leaves the user's device.",
        }
