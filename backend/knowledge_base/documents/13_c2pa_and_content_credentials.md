# C2PA and Content Credentials

## Overview
The Coalition for Content Provenance and Authenticity (C2PA) defines cryptographically signed manifests (Content Credentials) that bind media assets to their creator, capture device, editing history, and generative AI assertions.

## Verification Outcomes
- **Valid signature & trusted chain:** Cryptographic binding matches the asset bytes and the signing certificate chains to a recognized trust anchor.
- **Valid signature & untrusted/self-signed cert:** The manifest is cryptographically intact (bytes unchanged since signing), but the signer identity is not anchored in a trusted CA list. Report this nuance clearly—do NOT equate an untrusted test certificate with tampering.
- **Invalid/broken manifest:** Asset bytes were modified after signing without updating the manifest, or signature verification failed. This is a strong integrity signal.
- **No C2PA manifest found:** Most consumer cameras, smartphones, and older media lack C2PA credentials. Absence of a manifest is `Not Present` / insufficient provenance information—NEVER proof of forgery.

## Integration Rule
Always report C2PA verification outcome separately from visual/audio deepfake detector scores. A valid C2PA manifest stating an image was AI-generated confirms synthetic origin even if a pixel detector scores low.
