# EXIF and Media Metadata Forensics

## Purpose
Metadata embedded in image, video, audio, and document containers records technical capture details, software tools, encoding parameters, and timestamps.

## Primary vs. Fallback Extraction
- **ExifTool (preferred):** Extracts comprehensive EXIF, XMP, IPTC, MakerNotes, QuickTime, and PDF tags.
- **Python fallback:** When ExifTool is not installed, use `Pillow`, `pypdf`, `python-docx`, and `ffprobe` to extract available core tags, and report honestly that ExifTool is unavailable.

## Distinguishing Missing Metadata from Suspicious Inconsistencies
- **Missing metadata is normal:** Social media platforms, messaging apps (WhatsApp, Telegram, Discord), screenshots, and privacy-stripping tools routinely remove EXIF/XMP fields. NEVER treat absent EXIF, GPS, or camera tags as proof of forgery or manipulation.
- **Suspicious inconsistencies:** Meaningful red flags include mismatched file extensions vs. magic bytes (e.g., a PNG renamed `.jpg`), creation timestamps later than modification timestamps, implausible future dates, or editing-software tags contradicting claimed direct-camera provenance.

## Timestamp Discipline
- Filesystem timestamps change on download, copy, or extraction and should never be equated to original capture time.
- Timezone offsets differ across devices and cloud services; inspect UTC offsets before flagging apparent multi-hour discrepancies.
