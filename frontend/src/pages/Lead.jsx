import { Link } from '../components/Link';
import { useState } from 'react';
import { motion } from 'framer-motion';
import { useStore } from '../store';
import { AGENTS } from '../data/mock';
import { Panel, Badge, StatusPill, tone } from '../components/ui';

export default function Lead() {
  const { inv, progress, agentStatus, done } = useStore();
  const [sel, setSel] = useState(null);

  if (!inv) {
    return (
      <Panel title="LangGraph Lead Investigator">
        <p className="text-mute">
          No investigation selected. <Link className="text-cy underline" to="/new">Start a new investigation</Link>.
        </p>
      </Panel>
    );
  }

  const ready = done();
  const results = inv.agent_results || {};
  const lead = inv.lead_report || {};
  const fusion = lead.fusion || {};
  const name = (a) => AGENTS.find((x) => x.id === a)?.name || a;
  const activeAgent = sel && inv.agents.includes(sel) ? sel : inv.agents[0];
  const activeRecord = activeAgent ? results[activeAgent] : null;

  const nodeColor = (id) => {
    const st = agentStatus(id);
    if (st === 'Pending' || st === 'Running') return '#38c6e8';
    const fStatus = results[id]?.finding_status;
    if (st === 'Failed') return '#e5555f';
    if (st === 'Model Unavailable' || st === 'Dataset Missing') return '#e2a93b';
    return { ok: '#3fbf7f', bad: '#e5555f', warn: '#e2a93b' }[fStatus] || '#8494ad';
  };

  return (
    <>
      <Panel title={`LangGraph investigation workflow: ${inv.id}`}>
        <div className="overflow-x-auto">
          <svg viewBox="0 0 900 340" className="w-full min-w-[640px]" fill="#e6edf7" fontSize="13">
            {inv.agents.map((id, i) => {
              const y = 20 + i * (300 / Math.max(1, inv.agents.length));
              const st = agentStatus(id);
              const p = progress(id);
              const running = st === 'Pending' || st === 'Running';
              const c = nodeColor(id);
              return (
                <g
                  key={id}
                  role="button"
                  tabIndex="0"
                  onClick={() => setSel(id)}
                  onKeyDown={(e) => e.key === 'Enter' && setSel(id)}
                  className="cursor-pointer"
                >
                  {[`M130 170C220 170 220 ${y + 18} 300 ${y + 18}`, `M540 ${y + 18}C620 ${y + 18} 620 170 700 170`].map((d) => (
                    <motion.path
                      key={d}
                      d={d}
                      fill="none"
                      stroke={c}
                      strokeDasharray="5 5"
                      animate={running ? { strokeDashoffset: [20, 0] } : {}}
                      transition={{ repeat: Infinity, duration: 0.7, ease: 'linear' }}
                    />
                  ))}
                  <rect x="300" y={y} width="240" height="38" rx="3" fill="#0d1729" stroke={c} strokeWidth={activeAgent === id ? 3 : 1} />
                  <text x="312" y={y + 23}>
                    {name(id)}
                  </text>
                  <text x="528" y={y + 23} textAnchor="end" fill={c} fontSize="11">
                    {st || `${p}%`}
                  </text>
                </g>
              );
            })}
            {[
              [10, 'Evidence intake'],
              [700, 'Lead Investigator'],
            ].map(([x, t]) => (
              <g key={t}>
                <rect x={x} y="145" width={x ? 190 : 120} height="50" rx="3" fill="#0d1729" stroke="#38c6e8" />
                <text x={x + (x ? 95 : 60)} y="175" textAnchor="middle">
                  {t}
                </text>
              </g>
            ))}
            {inv.stage2_triggered && ready && (
              <text x="795" y="220" textAnchor="middle" fill="#e2a93b">
                Stage 2 triggered
              </text>
            )}
          </svg>
        </div>
        {activeAgent && (
          <p>
            <b>{name(activeAgent)}: </b>
            {activeRecord?.summary || agentStatus(activeAgent)}{' '}
            <Link className="text-cy underline" to={'/agents/' + activeAgent}>
              Open agent
            </Link>
          </p>
        )}
      </Panel>

      {!ready ? (
        <Panel>Specialists are executing in the background. The Lead Investigator report will appear automatically when finished.</Panel>
      ) : (
        <div className="grid lg:grid-cols-2 gap-4">
          <Panel title="Specialist status & findings">
            {inv.agents.map((x) => {
              const rec = results[x];
              const execSt = rec?.execution_status || agentStatus(x);
              const showBadge = execSt === 'Completed';
              return (
                <div key={x} className="flex flex-wrap items-center gap-2 py-2 border-b border-line">
                  <span className="flex-1">{name(x)}</span>
                  <StatusPill status={execSt} />
                  {showBadge && <Badge s={rec?.finding_status || 'warn'} />}
                </div>
              );
            })}
          </Panel>

          <Panel title="Lead Investigator synthesis">
            {(lead.agent_counts || fusion.agent_counts) && (() => {
              const c = lead.agent_counts || fusion.agent_counts;
              if (!c || !Object.keys(c).length) return null;
              return (
                <div className="flex flex-wrap gap-2 text-xs font-mono mb-3">
                  <span className="px-2 py-0.5 border border-line rounded">Applicable: {c.applicable_agents ?? 0}</span>
                  <span className="px-2 py-0.5 border border-ok/40 text-ok rounded">Completed: {c.completed_agents ?? 0}</span>
                  <span className="px-2 py-0.5 border border-warn/40 text-warn rounded">Inconclusive: {c.inconclusive_agents ?? 0}</span>
                  <span className="px-2 py-0.5 border border-line text-mute rounded">N/A: {c.not_applicable_agents ?? 0}</span>
                  <span className="px-2 py-0.5 border border-warn/40 text-warn rounded">Unavailable: {c.unavailable_agents ?? 0}</span>
                  <span className="px-2 py-0.5 border border-bad/40 text-bad rounded">Failed: {c.failed_agents ?? 0}</span>
                </div>
              );
            })()}
            {lead.summary && <p className="mb-3">{lead.summary}</p>}
            <ul className="list-disc pl-5 space-y-1.5">
              {(fusion.reasoning_steps || []).map((step, i) => (
                <li key={i}>{step}</li>
              ))}
              {(fusion.disagreements || []).map((d, i) => (
                <li key={'d' + i} className="text-warn">
                  {d}
                </li>
              ))}
              {(fusion.missing_evidence || []).map((m, i) => (
                <li key={'m' + i} className="text-warn">
                  Missing/unavailable: {m}
                </li>
              ))}
            </ul>
            {lead.llm_model_used && (
              <p className="text-xs text-mute mt-3">
                Narrative formatted by local Ollama ({lead.llm_model_used}); classification and conflict checks computed deterministically in Python.
              </p>
            )}
          </Panel>

          {lead.ai_generated_content_assessment && (
            <Panel title="AI-GENERATED CONTENT ASSESSMENT">
              <div className="space-y-2 text-sm">
                <p>
                  <b>{lead.ai_generated_content_assessment.assessment}</b> — Status:{' '}
                  <span className="font-mono text-xs">{lead.ai_generated_content_assessment.status}</span> | Model:{' '}
                  <span className="font-mono text-xs">{lead.ai_generated_content_assessment.model_name}</span>
                  {lead.ai_generated_content_assessment.raw_ai_score !== null &&
                    lead.ai_generated_content_assessment.raw_ai_score !== undefined && (
                      <> | Raw AI score (uncalibrated): {(lead.ai_generated_content_assessment.raw_ai_score * 100).toFixed(1)}%</>
                    )}
                </p>
                <p>{lead.ai_generated_content_assessment.explanation}</p>
                {lead.ai_generated_content_assessment.text_coverage_percent !== null &&
                  lead.ai_generated_content_assessment.text_coverage_percent !== undefined && (
                    <p className="text-xs text-mute">
                      Text coverage: {lead.ai_generated_content_assessment.text_coverage_percent}% (
                      {lead.ai_generated_content_assessment.chunks_analyzed}/{lead.ai_generated_content_assessment.total_chunks} chunks)
                    </p>
                  )}
              </div>
            </Panel>
          )}

          {lead.document_authenticity_assessment && (
            <Panel title="DOCUMENT AUTHENTICITY ASSESSMENT">
              <div className="space-y-2 text-sm">
                <p>
                  <b>{lead.document_authenticity_assessment.document_name}</b> ({lead.document_authenticity_assessment.document_format}) —{' '}
                  <b>{lead.document_authenticity_assessment.classification}</b> (evidence strength:{' '}
                  {lead.document_authenticity_assessment.evidence_strength})
                </p>
                <p>{lead.document_authenticity_assessment.explanation}</p>
                {lead.document_authenticity_assessment.suspicious_indicators?.length > 0 && (
                  <ul className="list-disc pl-5 text-xs text-bad space-y-1">
                    {lead.document_authenticity_assessment.suspicious_indicators.map((s, i) => (
                      <li key={i}>{s}</li>
                    ))}
                  </ul>
                )}
              </div>
            </Panel>
          )}

          <div className={'panel lg:col-span-2 flex flex-wrap gap-4 items-center ' + (tone[inv.verdict] || tone.warn)}>
            <span className="text-2xl mr-auto">
              Final assessment: <Badge s={inv.verdict} verdict />
            </span>
            <Link className="btn" to={'/report/' + inv.id}>
              View report
            </Link>
            <Link className="btn" to="/vault">
              Open in Evidence Vault
            </Link>
          </div>
        </div>
      )}
    </>
  );
}
