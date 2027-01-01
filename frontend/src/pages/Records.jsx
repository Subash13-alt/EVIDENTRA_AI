import { Link } from '../components/Link';
import { useEffect, useState } from 'react';
import { useParams } from 'react-router-dom';
import { useStore } from '../store';
import { api, sha256 } from '../services/api';
import { AGENTS, VERDICT, RELEVANT } from '../data/mock';
import { Panel, Rows, Badge, StatusPill } from '../components/ui';

export function Vault() {
  const { inv, list, open, review, done } = useStore();
  const [note, setNote] = useState('');
  const [v, setV] = useState('warn');
  const [valid, setValid] = useState(null);
  const [test, setTest] = useState(false);
  const [err, setErr] = useState('');

  useEffect(() => {
    if (!inv?.audit?.length) {
      setValid(null);
      return;
    }
    (async () => {
      let prev = '0'.repeat(64);
      let ok = true;
      for (const [i, e] of inv.audit.entries()) {
        const action = test && i === 0 ? e.action + ' altered' : e.action;
        if (e.prev !== prev || (await sha256(prev + action + e.time)) !== e.hash) ok = false;
        prev = e.hash;
      }
      setValid(ok);
    })();
  }, [inv, test]);

  if (!inv) {
    return (
      <Panel title="Evidence Vault">
        <p className="text-mute">No investigations stored yet.</p>
      </Panel>
    );
  }

  const results = inv.agent_results || {};

  async function handleReview(action, verdictVal) {
    setErr('');
    try {
      await review(action, verdictVal, note);
      setNote('');
    } catch (e) {
      setErr(e.message || 'Review submission failed');
    }
  }

  return (
    <>
      <select className="field" value={inv.id} onChange={(e) => open(e.target.value)} aria-label="Investigation">
        {list.map((i) => (
          <option key={i.id} value={i.id}>
            {i.id}: {i.file}
          </option>
        ))}
      </select>

      <Panel title="Evidence record">
        <Rows
          data={[
            ['Investigation', inv.id],
            ['Original file SHA-256', inv.hash],
            ['Received', new Date(inv.date).toLocaleString()],
            ['Pipeline status', inv.status],
            ['Human review', inv.review + (inv.override ? ` (Override: ${VERDICT[inv.override] || inv.override})` : '')],
          ]}
        />
      </Panel>

      {done() && (
        <Panel title="Agent executions and model provenance">
          {inv.agents.map((a) => {
            const rec = results[a];
            const modelNames = rec?.models_used?.map((m) => `${m.model} (${m.status})`).join(', ') || AGENTS.find((x) => x.id === a)?.tech.join(', ');
              return (
                <div key={a} className="flex flex-wrap items-center gap-3 py-1.5 border-b border-line">
                  <span className="w-36 font-mono">{a}</span>
                  <span className="flex-1 text-xs">{modelNames}</span>
                  <StatusPill status={rec?.execution_status} />
                  {rec?.execution_status === 'Completed' && <Badge s={rec?.finding_status || 'warn'} />}
                </div>
              );
          })}
        </Panel>
      )}

      <Panel title="SHA-256 hash-chained audit trail">
        <p className={valid === false ? 'text-bad' : valid ? 'text-ok' : 'text-mute'}>
          {valid === null
            ? 'No audit events recorded'
            : valid
              ? 'Chain integrity verified'
              : 'Integrity check failed: a record was altered'}
        </p>
        {(inv.audit || []).map((e) => (
          <div key={e.hash} className="border-l border-cy pl-3 my-2 break-all">
            {e.action}
            <div className="font-mono text-xs text-mute">
              {e.time} | {e.prev.slice(0, 12)} to {e.hash.slice(0, 12)}
            </div>
          </div>
        ))}
        {(inv.audit || []).length > 0 && (
          <button className="btn" onClick={() => setTest(!test)}>
            {test ? 'Restore verification view' : 'Simulate tampering check'}
          </button>
        )}
      </Panel>

      <Panel title="Reviewer decision">
        <div className="flex flex-wrap gap-2">
          <input
            className="field flex-1"
            placeholder="Reason (required to override or escalate)"
            value={note}
            onChange={(e) => setNote(e.target.value)}
          />
          <select className="field" aria-label="Override assessment" value={v} onChange={(e) => setV(e.target.value)}>
            {Object.entries(VERDICT).map(([k, t]) => (
              <option key={k} value={k}>
                {t}
              </option>
            ))}
          </select>
          <button className="btn text-ok" disabled={!done()} onClick={() => handleReview('Confirmed', null)}>
            Confirm assessment
          </button>
          <button className="btn text-warn" disabled={!done() || !note.trim()} onClick={() => handleReview('Overridden', v)}>
            Override assessment
          </button>
          <button className="btn text-bad" disabled={!note.trim()} onClick={() => handleReview('Escalated', null)}>
            Escalate investigation
          </button>
        </div>
        {err && <p className="text-bad mt-2">{err}</p>}
      </Panel>
    </>
  );
}

export function History() {
  const { list, open, done } = useStore();
  const [q, setQ] = useState('');
  const [type, setT] = useState('');
  const [verdict, setV] = useState('');
  const [sort, setS] = useState(['date', -1]);

  const rows = list
    .filter(
      (i) =>
        (i.id + i.file).toLowerCase().includes(q.toLowerCase()) &&
        (!type || i.type === type) &&
        (!verdict || i.verdict === verdict)
    )
    .sort((a, b) => String(a[sort[0]]).localeCompare(String(b[sort[0]])) * sort[1]);

  return (
    <Panel>
      <div className="flex flex-wrap gap-2 mb-3">
        <input className="field flex-1" placeholder="Search ID or file name" value={q} onChange={(e) => setQ(e.target.value)} />
        <select className="field" aria-label="Media type" value={type} onChange={(e) => setT(e.target.value)}>
          <option value="">All media</option>
          {Object.keys(RELEVANT).map((t) => (
            <option key={t}>{t}</option>
          ))}
        </select>
        <select className="field" aria-label="Assessment" value={verdict} onChange={(e) => setV(e.target.value)}>
          <option value="">All assessments</option>
          {Object.entries(VERDICT).map(([k, t]) => (
            <option key={k} value={k}>
              {t}
            </option>
          ))}
        </select>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left whitespace-nowrap">
          <thead className="text-mute">
            <tr>
              {[
                ['id', 'Investigation ID'],
                ['file', 'File'],
                ['type', 'Media'],
                ['date', 'Date'],
                ['status', 'Execution'],
                ['review', 'Review'],
                ['verdict', 'Assessment'],
                ['agents', 'Agents'],
                ['', 'Report'],
              ].map(([k, t]) => (
                <th key={t} className="p-2">
                  <button disabled={!k} onClick={() => setS([k, sort[0] === k ? -sort[1] : 1])}>
                    {t}
                    {sort[0] === k ? (sort[1] > 0 ? ' ↑' : ' ↓') : ''}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((i) => (
              <tr key={i.id} className="border-t border-line">
                <td className="p-2 font-mono">{i.id}</td>
                <td className="p-2">{i.file}</td>
                <td className="p-2">{i.type}</td>
                <td className="p-2">{String(i.date).slice(0, 10)}</td>
                <td className="p-2">
                  <StatusPill status={i.status} />
                </td>
                <td className="p-2">{i.review}</td>
                <td className="p-2">{done(i) ? <Badge s={i.verdict} verdict /> : 'Pending'}</td>
                <td className="p-2">{i.agents?.length ?? 0}</td>
                <td className="p-2">
                  <Link className="text-cy underline" to={'/report/' + i.id} onClick={() => open(i.id)}>
                    View report
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!rows.length && <p className="text-mute p-3">No matching investigations found.</p>}
    </Panel>
  );
}

export function Report() {
  const { id } = useParams();
  const { list } = useStore();
  const [report, setReport] = useState(null);
  const [err, setErr] = useState('');

  useEffect(() => {
    setErr('');
    api.getReport(id).then(setReport).catch((e) => setErr(e.message));
  }, [id]);

  const localItem = list.find((i) => i.id === id);
  if (err && !localItem) {
    return (
      <Panel>
        Report not found ({err}).{' '}
        <Link to="/history" className="text-cy">
          Go to history
        </Link>
      </Panel>
    );
  }
  if (!report) return <Panel>Loading report for {id}…</Panel>;

  const lead = report.lead_agent_conclusion || {};
  const rev = report.reviewer_decision || {};

  return (
    <article className="max-w-3xl mx-auto space-y-4">
      <div className="flex flex-wrap gap-2 print:hidden">
        <button className="btn" onClick={() => print()}>
          Print view
        </button>
        <a className="btn bg-cy/15" href={api.getReportPdfUrl(id)} target="_blank" rel="noreferrer">
          Download PDF Report
        </a>
      </div>

      <Panel title="EVIDENTRA AI Forensic Investigation Report">
        <p className="mb-3">
          {report.file_name} was examined by {report.agents_executed?.length || 0} specialist agent(s). Lead assessment:{' '}
          <Badge s={lead.verdict_badge || 'warn'} verdict />
        </p>
        <Rows
          data={[
            ['Investigation ID', report.investigation_id],
            ['Media type', report.media_type],
            ['Size', `${report.file_size_bytes} bytes`],
            ['SHA-256', report.sha256_hash],
            ['Pipeline status', report.status],
            ['Conflict detected', lead.conflict_detected ? 'Yes (Stage 2 triggered)' : 'No direct conflict'],
            ...(report.agent_counts && Object.keys(report.agent_counts).length
              ? [[
                  'Agent execution breakdown',
                  `Applicable: ${report.agent_counts.applicable_agents ?? 0} | Completed: ${report.agent_counts.completed_agents ?? 0} | Inconclusive: ${report.agent_counts.inconclusive_agents ?? 0} | N/A: ${report.agent_counts.not_applicable_agents ?? 0} | Unavailable: ${report.agent_counts.unavailable_agents ?? 0} | Failed: ${report.agent_counts.failed_agents ?? 0}`,
                ]]
              : []),
            ['Human review', rev.review_status + (rev.override_verdict ? `, overridden to ${VERDICT[rev.override_verdict] || rev.override_verdict}` : '')],
          ]}
        />
        {lead.summary && <p className="mt-3 text-sm">{lead.summary}</p>}
        {(lead.fusion?.reasoning_steps || []).length > 0 && (
          <ul className="list-disc pl-5 mt-3 space-y-1 text-xs text-mute">
            {lead.fusion.reasoning_steps.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ul>
        )}
      </Panel>

      {report.ai_generated_content_assessment && (
        <Panel title="AI-GENERATED CONTENT ASSESSMENT">
          <Rows
            data={[
              ['Assessment', report.ai_generated_content_assessment.assessment],
              ['Detection status', report.ai_generated_content_assessment.status],
              ['Model name', report.ai_generated_content_assessment.model_name],
              ['Raw model prediction', report.ai_generated_content_assessment.predicted_label || 'N/A'],
              [
                'Raw AI score (uncalibrated)',
                report.ai_generated_content_assessment.raw_ai_score !== null &&
                report.ai_generated_content_assessment.raw_ai_score !== undefined
                  ? `${(report.ai_generated_content_assessment.raw_ai_score * 100).toFixed(1)}%`
                  : 'N/A',
              ],
              [
                'Text coverage',
                report.ai_generated_content_assessment.text_coverage_percent !== null &&
                report.ai_generated_content_assessment.text_coverage_percent !== undefined
                  ? `${report.ai_generated_content_assessment.text_coverage_percent}% (${report.ai_generated_content_assessment.chunks_analyzed}/${report.ai_generated_content_assessment.total_chunks} chunk(s))`
                  : 'N/A',
              ],
            ]}
          />
          <p className="mt-3 text-sm">{report.ai_generated_content_assessment.explanation}</p>
          {report.ai_generated_content_assessment.limitations?.length > 0 && (
            <ul className="list-disc pl-5 mt-2 space-y-1 text-xs text-mute">
              {report.ai_generated_content_assessment.limitations.map((l, i) => (
                <li key={i}>{l}</li>
              ))}
            </ul>
          )}
        </Panel>
      )}

      {report.document_authenticity_assessment && (
        <Panel title="DOCUMENT AUTHENTICITY ASSESSMENT">
          <Rows
            data={[
              ['Document name', report.document_authenticity_assessment.document_name],
              ['Format', report.document_authenticity_assessment.document_format],
              ['Final classification', report.document_authenticity_assessment.classification],
              ['Evidence strength', report.document_authenticity_assessment.evidence_strength],
            ]}
          />
          <p className="mt-3 text-sm">{report.document_authenticity_assessment.explanation}</p>
          {report.document_authenticity_assessment.suspicious_indicators?.length > 0 && (
            <div className="mt-3">
              <b className="text-xs text-bad">Suspicious indicators</b>
              <ul className="list-disc pl-5 mt-1 space-y-1 text-xs">
                {report.document_authenticity_assessment.suspicious_indicators.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            </div>
          )}
          <div className="grid md:grid-cols-2 gap-3 mt-3 text-xs">
            <div>
              <b className="text-ok">Checks passed</b>
              <ul className="list-disc pl-5 mt-1 space-y-1 text-mute">
                {(report.document_authenticity_assessment.checks_passed || []).map((c, i) => (
                  <li key={i}>{c}</li>
                ))}
              </ul>
            </div>
            <div>
              <b className="text-warn">Checks failed or unavailable</b>
              <ul className="list-disc pl-5 mt-1 space-y-1 text-mute">
                {(report.document_authenticity_assessment.checks_failed_or_unavailable || []).map((c, i) => (
                  <li key={i}>{c}</li>
                ))}
              </ul>
            </div>
          </div>
        </Panel>
      )}

      {report.c2pa_provenance && (
        <Panel title="C2PA Content Credentials & Provenance">
          {(() => {
            const c = report.c2pa_provenance;
            const st = c.status || 'UNAVAILABLE';
            const sig = c.signature_info || {};
            const stTone =
              st === 'VERIFIED'
                ? 'text-ok border-ok/50 bg-ok/10'
                : st === 'INVALID'
                  ? 'text-bad border-bad/50 bg-bad/10'
                  : 'text-mute border-line bg-ink';
            return (
              <div className="space-y-2">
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
                    ['AI-generation asserted', c.ai_generative_assertion ? `Yes (${(c.ai_source_types || []).join(', ')})` : 'No'],
                  ]}
                />
                {c.reason && <p className="text-xs text-mute">{c.reason}</p>}
                {c.authenticity_caveat && <p className="text-xs text-mute italic">{c.authenticity_caveat}</p>}
              </div>
            );
          })()}
        </Panel>
      )}

      <Panel title="Specialist findings">
        {(report.agents_executed || []).map((a) => {
          const det = a.details || {};
          const unavail = det.unavailable_checks || [];
          const showBadge = a.execution_status === 'Completed';
          return (
            <div key={a.agent_id} className="py-2 border-b border-line space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <b>{a.agent_name}</b>
                <StatusPill status={a.execution_status} />
                {showBadge && <Badge s={a.finding_status} />}
                {a.score !== null && a.score !== undefined && (
                  <span className="font-mono text-xs text-mute">Raw signal: {(a.score * 100).toFixed(1)}%</span>
                )}
              </div>
              <p className="text-sm">{det.explanation || a.summary}</p>
              {a.execution_status !== 'Not Applicable' && unavail.length > 0 && (
                <p className="text-xs text-mute">Notes: {unavail.join(' | ')}</p>
              )}
              {a.error && <p className="text-xs text-bad">Error: {a.error}</p>}
            </div>
          );
        })}
      </Panel>

      {report.warnings_and_limitations?.length > 0 && (
        <Panel title="Warnings & limitations">
          <ul className="list-disc pl-5 space-y-1 text-xs text-mute">
            {report.warnings_and_limitations.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
          <p className="text-xs text-warn mt-3">{report.legal_disclaimer}</p>
        </Panel>
      )}
    </article>
  );
}

export function Settings() {
  const { offline, toggle, health, refreshHealth } = useStore();
  const [modelsDetail, setModelsDetail] = useState(null);
  const [ragStatus, setRagStatus] = useState(null);
  const [ragQueryText, setRagQueryText] = useState('How should missing EXIF or C2PA metadata be interpreted?');
  const [ragResult, setRagResult] = useState(null);
  const [ragBusy, setRagBusy] = useState(false);
  const [actionMsg, setActionMsg] = useState('');
  const ollama = modelsDetail?.ollama || health?.ollama || {};
  const datasets = health?.datasets || {};
  const mem = modelsDetail?.memory || health?.gpu || {};
  const modelList = modelsDetail?.models || [];

  const loadModels = () => {
    api.getModelsStatus().then(setModelsDetail).catch(() => {});
    api.getRagStatus().then(setRagStatus).catch(() => {});
  };

  useEffect(() => {
    loadModels();
  }, []);

  async function runRagTest() {
    if (!ragQueryText.trim()) return;
    setRagBusy(true);
    setRagResult(null);
    try {
      const res = await api.queryRag(ragQueryText.trim(), 5);
      setRagResult(res);
    } catch (e) {
      setRagResult({ status: 'ERROR', errors: [e.message] });
    } finally {
      setRagBusy(false);
    }
  }

  async function runAction(label, fn) {
    setActionMsg(`${label}…`);
    try {
      await fn();
      setActionMsg(`${label} completed.`);
      refreshHealth();
      loadModels();
    } catch (e) {
      setActionMsg(`${label} failed: ${e.message}`);
    }
  }

  return (
    <div className="space-y-4">
      <Panel title="Specialist agent routing">
        {AGENTS.map((a) => (
          <label key={a.id} className="flex justify-between py-2 border-b border-line">
            <span>{a.name} enabled</span>
            <input type="checkbox" checked={!offline.includes(a.id)} onChange={() => toggle(a.id)} />
          </label>
        ))}
        <p className="text-mute my-3 text-xs">
          Disabled agents are skipped when new investigations are submitted. Supporting workflows (Preprocessing, Anomaly, Evidence Verification, Integrity & Audit) run automatically.
        </p>
      </Panel>

      <Panel title="Local runtime, GPU/RAM & lazy model manager">
        <div className="flex flex-wrap gap-2 mb-3">
          <button className="btn" onClick={() => runAction('Refresh status', async () => { await refreshHealth(); loadModels(); })}>
            Refresh status
          </button>
          <button className="btn" onClick={() => runAction('Unload models', api.unloadModels)}>
            Free GPU/RAM
          </button>
          <button className="btn" onClick={() => runAction('Validate datasets', api.validateDatasets)}>
            Validate datasets
          </button>
          <button className="btn" onClick={() => runAction('Rebuild knowledge base', api.rebuildKnowledgeBase)}>
            Rebuild KB
          </button>
          <button className="btn" onClick={() => runAction('Rebuild Source index', api.rebuildSourceIndex)}>
            Rebuild Source index
          </button>
        </div>
        {actionMsg && <p className="text-xs text-cy mb-3">{actionMsg}</p>}
        <Rows
          data={[
            ['Ollama service', ollama.running ? `Running (${ollama.base_url})` : ollama.error || 'Offline'],
            ['Ollama Lead model', `${ollama.configured?.lead_model || 'qwen3.5:4b'} (${ollama.availability?.lead_model ? 'Installed' : 'Not found'})`],
            ['Ollama Embed model', `${ollama.configured?.embed_model || 'nomic-embed-text:latest'} (${ollama.availability?.embed_model ? 'Installed' : 'Not found'})`],
            ['Ollama loaded in memory', ollama.loaded_models?.length ? ollama.loaded_models.map((m) => `${m.name} (${m.size_mb} MB)`).join(', ') : 'None (idle)'],
            ['GPU / CUDA', mem.cuda_available ? `${mem.gpu_name} (VRAM free ${mem.vram_free_mb ?? '?'} / ${mem.vram_total_mb ?? '?'} MB)` : `${mem.gpu_name || 'No CUDA'} — PyTorch CPU mode (free VRAM ${mem.vram_free_mb ?? 'N/A'} MB)`],
            ['System RAM', mem.ram_total_gb ? `${mem.ram_used_gb} / ${mem.ram_total_gb} GB used (${mem.ram_percent}%)` : 'N/A'],
            ['Knowledge base docs', `${datasets.knowledge_base?.documents ?? 0} raw | BM25=${datasets.knowledge_base?.bm25_ready ? 'Ready' : 'No'} | FAISS=${datasets.knowledge_base?.faiss_ready ? 'Ready' : 'No'}`],
            ['Source reference images', `${datasets.source_images?.originals ?? 0} (COVERAGE: ${datasets.source_images?.coverage_count ?? 0}, OpenCLIP FAISS=${datasets.source_images?.clip_index_ready ? 'Ready' : 'No'})`],
            ['C2PA metadata test suite', datasets.metadata_eval?.c2pa_testfiles_present ? `Ready (${datasets.metadata_eval.files} files)` : 'Not found'],
            ['ExifTool', modelsDetail?.tools?.exiftool?.available ? `Ready (v${modelsDetail.tools.exiftool.version || 'detected'})` : 'Fallback mode (Python readers)'],
            ['Tesseract OCR', modelsDetail?.tools?.tesseract?.available ? `Ready (${modelsDetail.tools.tesseract.version || 'detected'})` : 'Not configured'],
            ['FFmpeg / FFprobe', `${modelsDetail?.tools?.ffmpeg?.available ? 'Ready' : 'Missing'} / ${modelsDetail?.tools?.ffprobe?.available ? 'Ready' : 'Missing'}`],
            ['Speech-to-text (optional)', modelsDetail?.tools?.libraries?.faster_whisper ? 'faster-whisper installed' : modelsDetail?.tools?.libraries?.openai_whisper ? 'openai-whisper installed' : 'Not installed (manual claims supported)'],
          ]}
        />
      </Panel>

      <Panel title="Local RAG pipeline diagnostics & query test">
        <Rows
          data={[
            ['RAG status', ragStatus?.status || 'Loading…'],
            ['Built-in forensic docs', `${ragStatus?.native_doc_count ?? 0} doc(s) (${ragStatus?.native_chunks_indexed ?? 0} chunk(s) indexed)`],
            ['Total indexed chunks', `${ragStatus?.indexed_chunks ?? 0} (BM25=${ragStatus?.bm25_ready ? 'Ready' : 'No'} | FAISS=${ragStatus?.faiss_ready ? 'Ready' : 'No'})`],
            ['Reindex needed', ragStatus?.needs_reindex ? 'Yes (docs changed since last index)' : 'No (up to date)'],
            ['Embed / Lead models', `${ragStatus?.ollama?.configured?.embed_model || 'nomic-embed-text:latest'} | ${ragStatus?.ollama?.configured?.lead_model || 'qwen3.5:4b'}`],
          ]}
        />
        <div className="flex flex-wrap gap-2 mt-3">
          <input
            className="field flex-1"
            placeholder="Test question against local forensic knowledge base…"
            value={ragQueryText}
            onChange={(e) => setRagQueryText(e.target.value)}
          />
          <button className="btn" disabled={ragBusy || !ragQueryText.trim()} onClick={runRagTest}>
            {ragBusy ? 'Querying…' : 'Test RAG query'}
          </button>
        </div>
        {ragResult && (
          <div className="mt-3 p-3 border border-line rounded space-y-2 text-xs">
            <p>
              <b>Status:</b> {ragResult.status} | <b>Context passed to LLM:</b> {ragResult.context_passed_to_llm ? `Yes (${ragResult.context_char_count} chars)` : 'No'} |{' '}
              <b>Model:</b> {ragResult.llm_model_used || 'None'}
            </p>
            {ragResult.source_names?.length > 0 && (
              <p className="text-mute">
                <b>Retrieved sources:</b> {ragResult.source_names.join(', ')}
              </p>
            )}
            {ragResult.answer && <p className="text-sm">{ragResult.answer}</p>}
            {ragResult.errors?.length > 0 && (
              <p className="text-warn">Warnings/errors: {ragResult.errors.join(' | ')}</p>
            )}
          </div>
        )}
      </Panel>

      {modelList.length > 0 && (
        <Panel title="Managed pretrained models (installed vs loaded)">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-mute">
                <tr>
                  <th className="p-2">Model</th>
                  <th className="p-2">Agent</th>
                  <th className="p-2">Installed</th>
                  <th className="p-2">Loaded</th>
                  <th className="p-2">Device</th>
                  <th className="p-2">Size</th>
                  <th className="p-2">License</th>
                </tr>
              </thead>
              <tbody>
                {modelList.map((m) => (
                  <tr key={m.key} className="border-t border-line">
                    <td className="p-2">{m.name}</td>
                    <td className="p-2 font-mono">{m.agent_id}</td>
                    <td className={'p-2 ' + (m.installed ? 'text-ok' : 'text-warn')}>{m.installed ? 'Yes' : m.optional ? 'Optional' : 'No'}</td>
                    <td className={'p-2 ' + (m.loaded ? 'text-cy' : 'text-mute')}>{m.loading ? 'Loading' : m.loaded ? 'Loaded' : 'Idle'}</td>
                    <td className="p-2 font-mono">{m.execution_device}</td>
                    <td className="p-2 font-mono">{m.size_mb > 0 ? `${m.size_mb} MB` : '—'}</td>
                    <td className="p-2 text-mute">{m.license}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </div>
  );
}
