# AI-Generated Text Detection in Documents

## Purpose
Local pretrained text classifiers (such as `Hello-SimpleAI/chatgpt-detector-roberta`) estimate statistical similarity between input prose and AI-generated training distributions.

## Chunking and Aggregation
- Transformer detectors enforce strict token limits (commonly 512 tokens). Long documents must be split into overlapping or sequential chunks before inference.
- Aggregate chunk probabilities carefully using weighted or distributional summaries, and report the percentage of extracted document text that was actually analyzed (coverage).
- Do not treat every chunk as independent forensic proof; repeated templates, legal boilerplate, or bulleted tables can bias individual chunks.

## Known Limitations and False Positives
- **Formal or non-native writing:** Concise, formulaic, academic, legal, or ESL prose frequently triggers elevated AI-text scores even when human-authored.
- **Short text:** Excerpts with too few words lack statistical signal and should be reported as insufficient text rather than forced into an AI/Human verdict.
- **Paraphrasing and editing:** Human editing of AI drafts—or AI grammar polishing of human drafts—blurs binary labels.
- **Domain mismatch:** Older GPT-3.5-era detectors may under-detect newer frontier models or misclassify structured OCR output containing typos.

## Forensic Interpretation Rule
An AI-text detector score is an investigative signal, NEVER standalone proof of fraud or authorship. Combine it with structural checks, provenance metadata, and human review. If local model weights are missing or OCR text is unavailable, report the AI detector as `Unavailable` or `Not Applicable`.
