# Document Forensics: PDF and DOCX Analysis

## Scope
Document forensics inspects digital office and portable documents (PDF, DOCX, scanned PDFs, and document images) for structural inconsistencies, unexpected modifications, embedded object risks, and metadata anomalies.

## PDF Structural Checks
- Extract embedded text per page and measure text density to detect scanned or image-only PDFs.
- Inspect object structure: incremental updates (multiple `%%EOF` markers), JavaScript actions, embedded files, annotations, or mismatched font encodings.
- Inspect digital signatures (`/ByteRange`, signature dictionaries). Missing signatures are common in everyday PDFs and do not indicate tampering.
- Note that incremental saves often occur legitimately when a user signs, annotates, or saves a PDF in standard viewers.

## DOCX XML Checks
- Treat `.docx` files as ZIP archives containing OpenXML parts (`word/document.xml`, `docProps/core.xml`, `docProps/app.xml`, `word/media/`).
- Check revision counts, editing time, creator/lastModifiedBy fields, comments, tracked changes (`w:ins`, `w:del`), and embedded media or macros (`vbaProject.bin`).
- Compare core XML timestamps with filesystem metadata while accounting for file copying, downloads, and email attachments that reset OS timestamps.

## Forensic Interpretation Rule
Unusual formatting, multiple revisions, or missing author metadata are NOT proof of forgery on their own. Report structural observations objectively as supporting indicators, and distinguish clearly between observed anomalies, missing information, and verified tampering.
