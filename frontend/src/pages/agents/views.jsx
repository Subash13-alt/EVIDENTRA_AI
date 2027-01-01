import { useState } from 'react';
import { Panel, Rows, Badge, Bar } from '../../components/ui';
import { mediaUrl } from '../../services/api';

const Pick = ({ items, sel, set, labelFn }) => (
  <div className="flex flex-wrap gap-2 mt-3">
    {items.map((x, i) => (
      <button key={i} className={'btn ' + (sel === i ? 'border-cy bg-cy/10' : '')} onClick={() => set(i)}>
        {labelFn(x, i)}
      </button>
    ))}
  </div>
);

export function image({ inv, finding, url }) {
  const d = finding?.details || {};
  const u = inv.type === 'image' ? url : null;
  const faceArt = (finding?.artifacts || []).find((a) => a.type === 'face_detection');
  const salArt = (finding?.artifacts || []).find((a) => a.type === 'saliency_overlay');

  return (
    <>
      <Panel title="Image inspection & model artifacts">
        <div className="grid md:grid-cols-2 gap-3">
          <figure className="min-w-0">
            <div className="aspect-video bg-ink border border-line overflow-hidden flex items-center justify-center">
              {faceArt ? (
                <img src={mediaUrl(faceArt.url)} className="max-h-full object-contain" alt="Face detection boxes" />
              ) : u ? (
                <img src={u} className="max-h-full object-contain" alt="Uploaded evidence" />
              ) : (
                <span className="text-mute">No preview image</span>
              )}
            </div>
            <figcaption className="text-mute mt-1">
              {faceArt ? faceArt.label : 'Original image (no face boxes annotated)'}
            </figcaption>
          </figure>
          <figure className="min-w-0">
            <div className="aspect-video bg-ink border border-line overflow-hidden flex items-center justify-center p-3 text-center">
              {salArt ? (
                <img src={mediaUrl(salArt.url)} className="max-h-full object-contain" alt="Input-gradient saliency overlay" />
              ) : (
                <span className="text-mute text-xs">
                  {d.outside_supported_domain
                    ? 'No frontal face detected — outside FaceForensics++ C23 face domain.'
                    : finding?.execution_status === 'Model Unavailable'
                      ? 'Saliency overlay unavailable: model weights not downloaded yet.'
                      : 'No saliency overlay generated for this run.'}
                </span>
              )}
            </div>
            <figcaption className="text-mute mt-1">
              {salArt ? salArt.label : 'Model activation artifact'}
            </figcaption>
          </figure>
        </div>
      </Panel>
      <Panel title="Image diagnostics (independent specialist tasks)">
        <Rows
          data={[
            ['Resolution', d.width ? `${d.width} x ${d.height}` : 'N/A'],
            ['Format', d.file_format || 'N/A'],
            ['Faces detected', d.faces_detected ?? 0],
            ['Domain check', d.domain_note || 'N/A'],
            [
              'Face manipulation (FF++ C23)',
              d.inference?.available
                ? d.outside_supported_domain
                  ? 'Skipped (no frontal face)'
                  : `${d.inference.predicted_label || 'N/A'} (raw Fake ${d.inference.fake_probability ?? 'N/A'}, Real ${d.inference.real_probability ?? 'N/A'})`
                : d.inference?.error || 'Model Unavailable',
            ],
            [
              'AI-generated (Imager-1-Pro)',
              d.imager_1_pro?.available && d.imager_1_pro?.ai_probability !== null && d.imager_1_pro?.ai_probability !== undefined
                ? `${d.imager_1_pro.predicted_label} (raw AI ${d.imager_1_pro.ai_probability}, Real ${d.imager_1_pro.real_probability})`
                : d.imager_1_pro?.error || 'Not Installed / Skipped',
            ],
            [
              'AI-generated (Smaug)',
              d.smaug_ai_detector?.available && d.smaug_ai_detector?.ai_probability !== null && d.smaug_ai_detector?.ai_probability !== undefined
                ? `${d.smaug_ai_detector.predicted_label} (raw AI ${d.smaug_ai_detector.ai_probability}, crops ${d.smaug_ai_detector.crops_used})`
                : 'Optional / Not Installed',
            ],
          ]}
        />
        {d.note_no_blind_averaging && (
          <p className="text-xs text-mute mt-2">{d.note_no_blind_averaging}</p>
        )}
      </Panel>
    </>
  );
}

export function video({ inv, finding, url }) {
  const d = finding?.details || {};
  const frames = d.frames || [];
  const [i, set] = useState(0);
  const current = frames[i];

  return (
    <Panel title="Sampled video frames & timestamps">
      {inv.type === 'video' && url && <video src={url} controls className="w-full max-h-80 mb-3" />}
      <Rows
        data={[
          ['Resolution', d.width ? `${d.width} x ${d.height}` : 'N/A'],
          ['FPS / Duration', d.duration_sec ? `${d.fps} fps / ${d.duration_sec} s` : 'N/A'],
          ['Sampled frames', d.sampled_count ?? frames.length],
          [
            'Face deepfake (FTIMS Bi-LSTM)',
            d.ftims_video_detector?.available && d.ftims_video_detector?.fake_probability !== null && d.ftims_video_detector?.fake_probability !== undefined
              ? `${d.ftims_video_detector.predicted_label} (raw FAKE ${d.ftims_video_detector.fake_probability}, ${d.ftims_video_detector.faces_used} faces)`
              : d.ftims_video_detector?.error || 'Not Available / Outside Domain',
          ],
          [
            'AI-generated video (GPTTrace v8)',
            d.gpttrace_video_detector?.available && d.gpttrace_video_detector?.median_logit !== null && d.gpttrace_video_detector?.median_logit !== undefined
              ? `${d.gpttrace_video_detector.predicted_label} (median logit ${d.gpttrace_video_detector.median_logit}, served>=2.08)`
              : 'Optional / Not Installed',
          ],
          [
            'Frame score range (uncalibrated)',
            d.frame_score_min !== null && d.frame_score_min !== undefined
              ? `${d.frame_score_min} – ${d.frame_score_max} (std ${d.frame_score_std})`
              : 'No face-scored frames',
          ],
        ]}
      />
      {frames.length > 0 && (
        <>
          <Pick items={frames} sel={i} set={set} labelFn={(fr) => `${fr.timecode} (${fr.faces_detected} face)`} />
          {current && (
            <div className="grid md:grid-cols-2 gap-4 mt-3">
              <div className="aspect-video bg-ink border border-line overflow-hidden flex items-center justify-center">
                {current.saliency_url ? (
                  <img src={mediaUrl(current.saliency_url)} alt={`Frame ${current.timecode}`} className="max-h-full object-contain" />
                ) : current.thumbnail_url ? (
                  <img src={mediaUrl(current.thumbnail_url)} alt={`Frame ${current.timecode}`} className="max-h-full object-contain" />
                ) : (
                  <span className="text-mute">No thumbnail</span>
                )}
              </div>
              <div>
                <p className="mb-2">{current.note}</p>
                <Rows
                  data={[
                    ['Timestamp', `${current.timestamp_sec} s (${current.timecode})`],
                    ['Faces detected', current.faces_detected],
                    ['Frame status', current.status],
                    ['Raw Fake score', current.fake_probability ?? 'N/A'],
                  ]}
                />
              </div>
            </div>
          )}
        </>
      )}
    </Panel>
  );
}

export function audio({ inv, finding, url }) {
  const d = finding?.details || {};
  const envelope = d.waveform_envelope || [];
  const chunks = d.chunks || [];

  return (
    <>
      <Panel title="Audio player & measured RMS envelope">
        {inv.type === 'audio' && url && <audio src={url} controls className="mb-3 w-full" />}
        {envelope.length > 0 ? (
          <div className="flex h-24 items-end gap-1 bg-ink border border-line p-2">
            {envelope.map((v, idx) => (
              <div
                key={idx}
                className="flex-1 bg-cy/80"
                style={{ height: `${Math.max(4, Math.round(v * 100))}%` }}
                title={`Bin ${idx + 1}: ${(v * 100).toFixed(0)}% relative RMS`}
              />
            ))}
          </div>
        ) : (
          <p className="text-mute">No waveform envelope available.</p>
        )}
        <Rows
          data={[
            ['Format', d.format_name || 'N/A'],
            ['Original -> Target SR', d.original_sample_rate ? `${d.original_sample_rate} Hz -> ${d.target_sample_rate} Hz` : 'N/A'],
            ['Duration', d.duration_sec !== undefined ? `${d.duration_sec} s` : 'N/A'],
            ['RMS / Peak', d.rms_level !== undefined ? `${d.rms_level} / ${d.peak_level}` : 'N/A'],
            ['ONNX provider', d.execution_provider || 'N/A'],
          ]}
        />
      </Panel>
      <Panel title="Chunked ONNX speech predictions">
        {chunks.length > 0 ? (
          chunks.map((c) => (
            <div key={c.chunk_index} className="flex flex-wrap gap-3 py-1.5 border-b border-line">
              <span className="font-mono">
                {c.start_sec}s – {c.end_sec}s
              </span>
              <Badge s={c.predicted_label === 'FAKE' ? 'bad' : 'ok'} />
              <span className="text-mute">
                FAKE {(c.fake_probability * 100).toFixed(1)}% | REAL {(c.real_probability * 100).toFixed(1)}%
              </span>
            </div>
          ))
        ) : (
          <p className="text-mute">{d.condition_note || 'No ONNX chunk scores produced.'}</p>
        )}
      </Panel>
    </>
  );
}

export function document({ finding }) {
  const d = finding?.details || {};
  const assess = d.authenticity_assessment || {};
  const ai = d.ai_content_assessment || null;
  const pdf = d.pdf_findings || null;
  const docx = d.docx_findings || null;
  const ocr = d.ocr_findings || null;
  const imgf = d.image_forensics || null;
  const metaKeys = d.metadata_findings ? Object.keys(d.metadata_findings) : [];
  const clsTone =
    assess.classification === 'SUSPICIOUS'
      ? 'text-bad border-bad/50 bg-bad/10'
      : assess.classification === 'LIKELY AUTHENTIC'
        ? 'text-ok border-ok/50 bg-ok/10'
        : 'text-warn border-warn/50 bg-warn/10';
  const aiTone =
    ai?.assessment === 'Likely AI-generated'
      ? 'text-bad border-bad/50 bg-bad/10'
      : ai?.assessment === 'Likely Human-written'
        ? 'text-ok border-ok/50 bg-ok/10'
        : 'text-warn border-warn/50 bg-warn/10';

  return (
    <>
      {ai && (
        <Panel title="AI-GENERATED CONTENT ASSESSMENT (Separate Text Authorship Check)">
          <div className={`border p-3 mb-3 ${aiTone}`}>
            <div className="flex flex-wrap items-center gap-3 mb-2">
              <b className="text-lg">{ai.assessment || 'Inconclusive'}</b>
              <span className="text-xs font-mono">Status: {ai.status}</span>
            </div>
            <p className="text-sm">{ai.explanation}</p>
          </div>
          <Rows
            data={[
              ['Model', ai.model_name || 'Hello-SimpleAI/chatgpt-detector-roberta'],
              ['Detection status', ai.status || 'UNKNOWN'],
              ['Execution device', ai.execution_device || 'unloaded'],
              ['Raw model prediction', ai.predicted_label || 'N/A'],
              [
                'Raw AI / Human score (uncalibrated)',
                ai.raw_ai_score !== null && ai.raw_ai_score !== undefined
                  ? `AI ${(ai.raw_ai_score * 100).toFixed(1)}% / Human ${((ai.raw_human_score ?? 1 - ai.raw_ai_score) * 100).toFixed(1)}%`
                  : 'N/A',
              ],
              [
                'Analyzed text coverage',
                ai.text_coverage_percent !== null && ai.text_coverage_percent !== undefined
                  ? `${ai.text_coverage_percent}% (${ai.chunks_analyzed}/${ai.total_chunks} chunk(s), ${ai.analyzed_tokens}/${ai.total_tokens} tokens)`
                  : 'N/A',
              ],
            ]}
          />
          {ai.supporting_findings?.length > 0 && (
            <ul className="list-disc pl-5 mt-3 space-y-1 text-xs text-mute">
              {ai.supporting_findings.map((s, idx) => (
                <li key={idx}>{s}</li>
              ))}
            </ul>
          )}
          {ai.limitations?.length > 0 && (
            <div className="mt-3 text-xs text-mute">
              <b className="text-warn">Detection limitations</b>
              <ul className="list-disc pl-5 mt-1 space-y-1">
                {ai.limitations.map((l, idx) => (
                  <li key={idx}>{l}</li>
                ))}
              </ul>
            </div>
          )}
        </Panel>
      )}

      <Panel title="DOCUMENT AUTHENTICITY ASSESSMENT">
        <div className={`border p-3 mb-3 ${clsTone}`}>
          <div className="flex flex-wrap items-center gap-3 mb-2">
            <b className="text-lg">{assess.classification || d.classification || 'INCONCLUSIVE'}</b>
            <span className="text-xs font-mono">Evidence strength: {assess.evidence_strength || 'Insufficient'}</span>
          </div>
          <p className="text-sm">{assess.explanation || finding?.summary || 'No assessment explanation recorded.'}</p>
        </div>
        <Rows
          data={[
            ['Document name', assess.document_name || d.file_name || 'N/A'],
            ['Format', assess.document_format || d.document_format || 'N/A'],
            ['Text extraction status', d.extracted_text_status || 'N/A'],
            ['Extracted length', `${d.extracted_word_count ?? 0} word(s) / ${d.extracted_char_count ?? 0} char(s)`],
            ['Pages', d.page_count ?? 'N/A'],
            ['Digital signature', d.signature_status || 'UNKNOWN'],
            ['C2PA credentials', d.c2pa_status || 'MISSING'],
            ['Metadata fields found', metaKeys.length],
          ]}
        />
        {assess.suspicious_indicators?.length > 0 && (
          <div className="mt-3">
            <b className="text-sm text-bad">Detected suspicious indicators</b>
            <ul className="list-disc pl-5 mt-1 space-y-1 text-sm">
              {assess.suspicious_indicators.map((s, idx) => (
                <li key={idx}>{s}</li>
              ))}
            </ul>
          </div>
        )}
        <div className="grid md:grid-cols-2 gap-4 mt-3 text-xs">
          <div>
            <b className="text-ok">Checks passed</b>
            <ul className="list-disc pl-5 mt-1 space-y-1 text-mute">
              {(assess.checks_passed || []).map((c, idx) => (
                <li key={idx}>{c}</li>
              ))}
            </ul>
          </div>
          <div>
            <b className="text-warn">Checks failed or unavailable</b>
            <ul className="list-disc pl-5 mt-1 space-y-1 text-mute">
              {(assess.checks_failed_or_unavailable || []).map((c, idx) => (
                <li key={idx}>{c}</li>
              ))}
            </ul>
          </div>
        </div>
      </Panel>

      {pdf && (
        <Panel title="PDF structural findings">
          <Rows
            data={[
              ['Valid PDF container', pdf.valid_pdf ? 'Yes' : 'No'],
              ['Header', pdf.header || 'N/A'],
              ['Encrypted', pdf.encrypted ? 'Yes' : 'No'],
              ['Incremental updates (%%EOF count)', pdf.eof_marker_count ?? 'N/A'],
              ['Embedded JavaScript', pdf.has_javascript ? 'Detected' : 'None'],
              ['OpenAction / AA', pdf.has_open_action ? 'Detected' : 'None'],
              ['Embedded images', pdf.embedded_image_count ?? 0],
              ['Likely scanned PDF', pdf.is_scanned_likely ? 'Yes' : 'No'],
            ]}
          />
        </Panel>
      )}

      {docx && (
        <Panel title="DOCX OOXML structural findings">
          <Rows
            data={[
              ['Valid OOXML archive', docx.valid_docx ? 'Yes' : 'No'],
              ['Archive entries', docx.archive_entry_count ?? 0],
              ['Paragraphs / Tables', `${docx.paragraph_count ?? 0} / ${docx.table_count ?? 0}`],
              ['Embedded media files', docx.embedded_media_count ?? 0],
              ['Embedded VBA macros', docx.has_macros ? 'Detected' : 'None'],
              ['Tracked changes (ins/del)', `${docx.tracked_insertions ?? 0} / ${docx.tracked_deletions ?? 0}`],
              ['Comments / OLE objects', `${docx.has_comments ? 'Yes' : 'No'} / ${docx.has_embeddings ? 'Yes' : 'No'}`],
              ['External relationships', docx.external_relationships?.length ?? 0],
              ['Unique fonts used', docx.unique_fonts?.length ?? 0],
            ]}
          />
        </Panel>
      )}

      {ocr && ocr.status !== 'NOT_APPLICABLE' && (
        <Panel title="OCR findings (Tesseract)">
          <Rows
            data={[
              ['OCR status', ocr.status || 'UNAVAILABLE'],
              ['Pages processed', ocr.pages_processed ?? 0],
              ['Words extracted', ocr.word_count ?? 0],
              ['Mean confidence', ocr.mean_confidence !== null && ocr.mean_confidence !== undefined ? `${ocr.mean_confidence}%` : 'N/A'],
              ['Note', ocr.reason || 'OCR completed'],
            ]}
          />
        </Panel>
      )}

      {imgf && imgf.analyzed_count > 0 && (
        <Panel title="Document image forensics (ELA & noise residuals)">
          <Rows
            data={[
              ['Images inspected', imgf.analyzed_count],
              ['Source', imgf.source || 'image'],
              ['Visual indicators flagged', imgf.visual_indicators?.length ?? 0],
            ]}
          />
          {imgf.visual_indicators?.length > 0 && (
            <ul className="list-disc pl-5 mt-2 space-y-1 text-xs">
              {imgf.visual_indicators.map((vi, idx) => (
                <li key={idx}>{vi.description}</li>
              ))}
            </ul>
          )}
          <p className="text-xs text-mute mt-2">{imgf.limitation}</p>
        </Panel>
      )}

      {metaKeys.length > 0 && (
        <Panel title="Extracted document metadata">
          <Rows data={metaKeys.slice(0, 15).map((k) => [k, String(d.metadata_findings[k])])} />
        </Panel>
      )}
    </>
  );
}

export function claim({ finding }) {
  const d = finding?.details || {};
  const evidence = d.retrieved_evidence || [];
  const [i, set] = useState(0);
  const current = evidence[i];

  return (
    <Panel title="Claim verification (local RAG)">
      {d.explanation && <p className="text-sm mb-3">{d.explanation}</p>}
      <Rows
        data={[
          ['Claim source', d.claim_source || 'none'],
          ['Normalized claim', d.normalized_claim || 'None provided'],
          ['Detected script', d.detected_script || 'N/A'],
          ['Knowledge base documents', d.indexed_document_count ?? 0],
          ['Stance summary', d.stance_summary || 'N/A'],
        ]}
      />
      {d.extraction_notes?.length > 0 && (
        <ul className="list-disc pl-5 mt-2 space-y-1 text-xs text-mute">
          {d.extraction_notes.map((n, idx) => (
            <li key={idx}>{n}</li>
          ))}
        </ul>
      )}
      {d.unavailable_checks?.length > 0 && (
        <div className="mt-2 text-xs text-mute">
          <b>Technical notes</b>
          <ul className="list-disc pl-5 mt-1 space-y-1">
            {d.unavailable_checks.map((u, idx) => (
              <li key={idx}>{u}</li>
            ))}
          </ul>
        </div>
      )}
      {d.claim_results?.length > 0 && (
        <div className="my-3 space-y-2">
          <b className="text-sm">Extracted atomic claims</b>
          {d.claim_results.map((cr, idx) => (
            <div key={idx} className="border-l-2 border-cy pl-3 text-sm">
              <div className="flex flex-wrap gap-2 items-center">
                <span className="font-mono text-xs text-cy">[{cr.outcome}]</span>
                <span>{cr.claim}</span>
              </div>
              {cr.interpretation && <p className="text-xs text-mute mt-0.5">{cr.interpretation}</p>}
              {cr.citations?.length > 0 && (
                <p className="text-xs text-ok mt-0.5">Verified citations: {cr.citations.join(', ')}</p>
              )}
            </div>
          ))}
        </div>
      )}
      {d.llm_interpretation && !d.claim_results?.length && (
        <div className="border-l-2 border-cy pl-3 my-3">
          <b>LLM Interpretation ({d.llm_model_used || 'Ollama'}):</b>
          <p>{d.llm_interpretation}</p>
        </div>
      )}
      {evidence.length > 0 ? (
        <>
          <Pick items={evidence} sel={i} set={set} labelFn={(e) => `${e.title} (${e.combined_score})`} />
          {current && (
            <blockquote className="border-l-2 border-warn pl-3 mt-3 space-y-1">
              <b>
                Retrieved passage: {current.title} [{current.source}]
              </b>
              <p>{current.excerpt}</p>
              {current.url && (
                <a className="text-cy underline" href={current.url} target="_blank" rel="noreferrer">
                  Source reference
                </a>
              )}
            </blockquote>
          )}
        </>
      ) : (
        <p className="text-mute mt-3">
          {finding?.execution_status === 'Not Applicable'
            ? 'No claim available to verify for this submission.'
            : d.knowledge_base_ready
              ? 'No matching passages found in the local knowledge base.'
              : 'Local knowledge base is empty. Add documents to backend/knowledge_base/documents/ and build indexes.'}
        </p>
      )}
    </Panel>
  );
}

export function metadata({ finding }) {
  const d = finding?.details || {};
  const exifCount = d.exif_fields ? Object.keys(d.exif_fields).length : 0;
  const suspicious = d.suspicious_inconsistencies || [];
  const missing = d.missing_fields || [];
  const benign = d.benign_observations || [];
  const unavailable = d.unavailable_checks || [];

  return (
    <>
      <Panel title="File metadata & provenance">
        {d.explanation && <p className="text-sm mb-3">{d.explanation}</p>}
        <Rows
          data={[
            ['File', d.file_name || 'N/A'],
            ['SHA-256', d.sha256_hash || 'N/A'],
            ['MIME / Size', `${d.mime_guess || 'N/A'} (${d.file_size_bytes ?? 0} bytes)`],
            ['Magic-byte signature', d.magic_signature_valid === false ? 'MISMATCH (Suspicious)' : 'Valid'],
            ['Extractor', d.exif_source || 'N/A'],
            ['Extracted tags', exifCount],
            ['Device', d.device_make_model || 'UNKNOWN'],
            ['Software / Encoder', d.software_tag || 'UNKNOWN'],
          ]}
        />
      </Panel>
      <Panel title="C2PA Content Credentials & provenance">
        {(() => {
          const c = d.c2pa_details || {};
          const st = d.c2pa_status || c.status || 'UNAVAILABLE';
          const sig = c.signature_info || {};
          const stTone =
            st === 'VERIFIED'
              ? 'text-ok border-ok/50 bg-ok/10'
              : st === 'INVALID'
                ? 'text-bad border-bad/50 bg-bad/10'
                : 'text-mute border-line bg-ink';
          return (
            <div className="space-y-3">
              <div className={`inline-block border rounded-sm px-2.5 py-0.5 text-xs font-mono ${stTone}`}>
                C2PA Status: {st}
              </div>
              <Rows
                data={[
                  ['Manifest present', c.manifest_present === true ? 'Yes' : c.manifest_present === false ? 'No' : 'Unknown'],
                  ['Signature valid', c.signature_valid === true ? 'Yes' : c.signature_valid === false ? 'No (Invalid)' : 'N/A'],
                  ['Certificate trust', c.certificate_trust || 'N/A'],
                  ['Claim generator / App', c.claim_generator || c.application || 'N/A'],
                  ['Signer / Issuer', sig.issuer || 'N/A'],
                  ['Signing time', sig.time || 'N/A'],
                  ['Algorithm', sig.alg || 'N/A'],
                  ['Manifests / Ingredients', `${c.manifest_count ?? 0} / ${(c.ingredients || []).length}`],
                  ['AI-generation asserted', c.ai_generative_assertion ? `Yes (${(c.ai_source_types || []).join(', ')})` : 'No'],
                ]}
              />
              {c.actions?.length > 0 && (
                <div className="text-xs">
                  <b>Recorded creation / editing actions</b>
                  <ul className="list-disc pl-5 mt-1 space-y-0.5 text-mute">
                    {c.actions.map((a, idx) => (
                      <li key={idx}>
                        <span className="font-mono">{a.action}</span>
                        {a.software_agent ? ` — ${a.software_agent}` : ''}
                        {a.digital_source_type ? ` [${a.digital_source_type}]` : ''}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              {c.validation_errors?.length > 0 && (
                <div className="text-xs text-bad">
                  <b>Validation errors</b>
                  <ul className="list-disc pl-5 mt-1 space-y-0.5">
                    {c.validation_errors.map((e, idx) => (
                      <li key={idx}>
                        <span className="font-mono">{e.code}</span>: {e.explanation}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              {c.reason && <p className="text-xs text-mute">{c.reason}</p>}
              {c.authenticity_caveat && <p className="text-xs text-mute italic">{c.authenticity_caveat}</p>}
            </div>
          );
        })()}
      </Panel>
      {suspicious.length > 0 && (
        <Panel title="Suspicious metadata inconsistencies">
          <ul className="list-disc pl-5 space-y-1 text-bad text-sm">
            {suspicious.map((a, idx) => (
              <li key={idx}>{a}</li>
            ))}
          </ul>
        </Panel>
      )}
      {missing.length > 0 && (
        <Panel title="Missing metadata fields (NOT proof of forgery)">
          <ul className="list-disc pl-5 space-y-1 text-xs text-mute">
            {missing.map((m, idx) => (
              <li key={idx}>{m}</li>
            ))}
          </ul>
        </Panel>
      )}
      {benign.length > 0 && (
        <Panel title="Benign observations">
          <ul className="list-disc pl-5 space-y-1 text-xs text-mute">
            {benign.map((b, idx) => (
              <li key={idx}>{b}</li>
            ))}
          </ul>
        </Panel>
      )}
      {unavailable.length > 0 && (
        <Panel title="Technical notes & fallback details">
          <ul className="list-disc pl-5 space-y-1 text-xs text-mute">
            {unavailable.map((u, idx) => (
              <li key={idx}>{u}</li>
            ))}
          </ul>
        </Panel>
      )}
    </>
  );
}

export function source({ finding }) {
  const d = finding?.details || {};
  const matches = d.matches || [];
  const clipMatches = d.clip_matches || [];
  const topClip = d.top_clip_candidates || [];
  const cvMatches = d.opencv_matches || [];
  const [i, set] = useState(0);
  const current = matches[i];

  return (
    <Panel title="Local reference similarity search">
      <p className="text-xs text-mute mb-2">{d.scope_notice}</p>
      {d.explanation && <p className="text-sm mb-3">{d.explanation}</p>}
      <Rows
        data={[
          ['Query pHash (64-bit)', d.query_phash || 'N/A'],
          ['Local collections', d.collections?.join(', ') || 'None'],
          ['Local reference images indexed', d.reference_count ?? 0],
          [`pHash matches (Hamming <= ${d.phash_max_hamming ?? 12})`, matches.length],
          [`OpenCLIP matches (cosine >= ${d.clip_threshold ?? 0.78})`, clipMatches.length],
          ['OpenCV ORB candidates verified', cvMatches.length],
        ]}
      />
      {(clipMatches.length > 0 || topClip.length > 0) && (
        <div className="mt-3 space-y-1">
          <b className="text-sm">
            {clipMatches.length > 0 ? 'OpenCLIP ViT-B-32 matches' : 'Closest OpenCLIP neighbors (below match threshold)'}
          </b>
          {(clipMatches.length > 0 ? clipMatches : topClip.slice(0, 3)).map((cm, idx) => (
            <div key={idx} className="flex flex-wrap justify-between text-xs border-b border-line py-1">
              <span>
                {cm.filename} ({cm.collection})
                {cm.is_tampered_variant ? ` [tampered variant of ${cm.paired_original || 'pair'}]` : ''}
              </span>
              <span className={'font-mono ' + (clipMatches.length > 0 ? 'text-cy' : 'text-mute')}>
                cosine {(cm.clip_cosine_similarity * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      )}
      {cvMatches.length > 0 && (
        <div className="mt-3 space-y-1">
          <b className="text-sm">OpenCV ORB keypoint verification</b>
          {cvMatches.map((om, idx) => (
            <div key={idx} className="flex flex-wrap justify-between text-xs border-b border-line py-1">
              <span>
                {om.filename} ({om.collection})
                {om.is_tampered_variant ? ' [tampered variant]' : ''}
              </span>
              <span className={'font-mono ' + (om.structural_corroborated ? 'text-ok' : 'text-mute')}>
                {om.good_matches} good matches ({(om.match_ratio * 100).toFixed(1)}%)
              </span>
            </div>
          ))}
        </div>
      )}
      {matches.length > 0 && (
        <>
          <Pick items={matches} sel={i} set={set} labelFn={(m) => `${m.filename} (${Math.round(m.similarity * 100)}%)`} />
          {current && (
            <div className="mt-3 space-y-2">
              <Rows
                data={[
                  ['Reference ID', current.reference_id],
                  ['Collection', current.collection || 'local'],
                  ['Relative path', current.relative_path],
                  ['Tampered pair', current.is_tampered_variant ? `Yes (paired with ${current.paired_original || 'original'})` : 'No'],
                  ['Hamming distance', current.hamming_distance],
                  ['Similarity', `${(current.similarity * 100).toFixed(1)}%`],
                  ['Note', current.note],
                ]}
              />
              <Bar v={Math.round(current.similarity * 100)} />
            </div>
          )}
        </>
      )}
    </Panel>
  );
}
