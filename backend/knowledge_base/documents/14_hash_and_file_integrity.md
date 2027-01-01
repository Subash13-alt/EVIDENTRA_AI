# Hash and File Integrity Verification

## Purpose
Cryptographic hashing establishes exact byte-level identity and chain-of-custody integrity for digital evidence from intake through reporting.

## SHA-256 Properties
- SHA-256 produces a deterministic 64-character hexadecimal digest uniquely representing the exact byte sequence of a file.
- Flipping even a single bit (including modifying a metadata tag or re-saving a JPEG) produces a completely different SHA-256 hash.
- Recomputing SHA-256 during audit checks verifies that the stored evidence copy has not been altered during automated analysis.

## What Hashing Can and Cannot Prove
- **Proves:** Exact byte equality with a previously recorded copy or trusted reference hash.
- **Does NOT prove:** That the original file was authentic or unmanipulated before it was first hashed. A fabricated image still has a valid SHA-256 digest.

## Reporting Standard
Always record the full SHA-256 digest, exact byte size, and intake UTC timestamp in the investigation record, JSON report, and PDF report.
