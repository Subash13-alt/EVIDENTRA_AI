# Image Manipulation and Tampering Detection

**Type:** Internally authored forensic reference guidance.

Traditional image tampering differs from full AI synthesis and includes splicing (combining two photos), copy-move forgery (cloning regions within one photo), object removal/inpainting, and selective retouching.

## Analytical Signals
- **Face-swap/deepfake detectors:** FaceForensics++ models target DeepFake, FaceSwap, Face2Face, and NeuralTextures manipulations on aligned face crops. They are outside their domain on non-face scenes.
- **ELA & noise residuals:** Different JPEG compression histories or inconsistent sensor noise between regions can suggest localized editing, though legitimate overlays, text banners, and screenshots produce similar artifacts.
- **Copy-move matching:** Keypoint matchers (e.g., OpenCV ORB) and reference datasets such as COVERAGE (Wen et al., ICIP 2016) help identify duplicated or paired tampered variants.

## Interpretation Rules
Localized editing (cropping, brightness adjustment, redaction) does not imply malicious forgery. Always explain the specific signal and its limitations.
