# Source Matching and Perceptual Hashing

## Overview
Source Finder checks whether an uploaded image or sampled video frame closely matches a known local reference collection (such as the 200-image COVERAGE dataset) using complementary visual methods.

## Multi-Method Matching
- **Perceptual Hashing (pHash):** Generates compact frequency-domain hashes robust to mild resizing and compression. Small Hamming distances indicate near-duplicate or lightly edited copies.
- **Semantic Embeddings (OpenCLIP ViT-B-32 + FAISS):** Measures high-level visual similarity via cosine similarity in embedding space. Captures cropped, color-adjusted, or re-compressed variants.
- **Local Keypoint Verification (OpenCV ORB):** Compares distinctive local keypoints and geometric feature matches to verify shared structural content rather than coincidental global color similarity.

## Interpreting Matches and Non-Matches
- Always display actual candidate file paths and similarity scores returned by the index.
- High semantic similarity with weak ORB keypoint overlap may reflect a similar scene category rather than the exact same source photograph.
- **No match found is normal:** A small local reference dataset (e.g., 200 COVERAGE images) cannot cover the public web. `NO_MATCH_FOUND` means the asset was not found in the local reference corpus—NEVER proof of forgery or originality.
- Source Finder is `Not Applicable` for audio-only, document-only, or text-only investigations unless embedded images are explicitly submitted.
