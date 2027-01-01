# AI-Generated Video Detection

**Type:** Internally authored forensic reference guidance.

AI-generated video detectors (e.g., PE-Core/GPTTrace v8 frame-logit analyzers) evaluate visual and temporal characteristics associated with text-to-video and image-to-video generators (e.g., Sora, Veo, Kling, Runway, Pika, Wan).

## Key Distinctions
- **Face deepfakes vs. AI-generated video:** A face-swapped real clip may score low on a whole-video generator detector, while a fully synthetic landscape clip has no face for a FaceForensics++ detector.
- **No blind averaging:** Raw logits from a whole-video detector (e.g., GPTTrace median logit) and probabilities from a face-swap model (e.g., FTIMSDeepFake) operate on incompatible scales and must be reported separately.
- **Limitations:** Heavy compression, animations, CGI, and screen captures can degrade reliability. Always disclose the sampled frame count and model version.
