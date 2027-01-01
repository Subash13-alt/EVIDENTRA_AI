export const AGENTS = [
  { id: 'image', name: 'Image Forensics', tech: ['EfficientNet-B0 (FF++ C23)', 'OpenCV Haar', 'Input Saliency'] },
  { id: 'video', name: 'Video & Synchronization', tech: ['OpenCV Sampling', 'Frame Consistency', 'FFprobe'] },
  { id: 'audio', name: 'Audio Forensics', tech: ['Wav2Vec2-XLS-R (ONNX)', 'Librosa', 'SoundFile'] },
  { id: 'document', name: 'Document Forensics', tech: ['RoBERTa AI-Text', 'pypdf', 'python-docx', 'lxml', 'Tesseract OCR', 'ELA/Noise', 'C2PA'] },
  { id: 'claim', name: 'Claim Verification', tech: ['Qwen3.5 4B', 'Nomic Embed', 'FAISS', 'BM25'] },
  { id: 'metadata', name: 'Metadata & Provenance', tech: ['ExifTool', 'C2PA', 'FFprobe', 'SHA-256'] },
  { id: 'source', name: 'Source Finder', tech: ['ImageHash', 'pHash', 'Pillow'] },
];

export const RELEVANT = {
  image: ['image', 'claim', 'metadata', 'source'],
  video: ['image', 'video', 'audio', 'claim', 'metadata', 'source'],
  audio: ['audio', 'claim', 'metadata', 'source'],
  document: ['document', 'claim', 'metadata', 'source'],
  text: ['claim', 'source', 'metadata'],
};

export const LABEL = {
  bad: 'Suspicious',
  ok: 'Verified',
  warn: 'Inconclusive',
};

export const VERDICT = {
  bad: 'Suspicious',
  ok: 'Likely Authentic',
  warn: 'Inconclusive',
};

export const EXEC_STATUS_TONE = {
  Pending: 'text-mute border-line bg-ink',
  Running: 'text-cy border-cy/50 bg-cy/10',
  Completed: 'text-ok border-ok/50 bg-ok/10',
  Failed: 'text-bad border-bad/50 bg-bad/10',
  'Model Unavailable': 'text-warn border-warn/50 bg-warn/10',
  'Dataset Missing': 'text-warn border-warn/50 bg-warn/10',
  'Not Implemented': 'text-mute border-line bg-ink',
  'Not Applicable': 'text-mute border-line bg-ink',
  'Insufficient Data': 'text-mute border-line bg-ink',
};
