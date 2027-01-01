import { Link } from '../../components/Link';
import { useParams, Navigate } from 'react-router-dom';
import { useEffect, useState } from 'react';
import { useStore } from '../../store';
import { AGENTS } from '../../data/mock';
import { api } from '../../services/api';
import { Panel, Bar, Badge, Rows, StatusPill } from '../../components/ui';
import * as V from './views';

export default function Agent() {
  const { id } = useParams();
  const { inv, progress, agentStatus, preview } = useStore();
  const a = AGENTS.find((x) => x.id === id);
  const [f, setF] = useState(null);

  const st = inv ? agentStatus(id) : null;

  useEffect(() => {
    setF(null);
    if (a && inv && inv.agents?.includes(id)) {
      api.getFinding(inv.id, id).then(setF).catch(() => setF(inv.agent_results?.[id] || null));
    }
  }, [inv?.id, id, st]);

  if (!a) return <Navigate to="/" />;
  if (!inv) {
    return (
      <Panel title={a.name}>
        <p className="text-mute">
          No active investigation. <Link className="text-cy underline" to="/new">Start a new investigation</Link>.
        </p>
      </Panel>
    );
  }

  const p = progress(id);
  const View = V[id];
  if (p === null) {
    return (
      <Panel title="Agent not used in this case">
        This agent did not run for {inv.file}.{' '}
        <Link className="text-cy underline" to="/new">
          Start another investigation
        </Link>
        .
      </Panel>
    );
  }

  const running = st === 'Pending' || st === 'Running' || !f;

  return (
    <>
      <p className="text-mute">{a.tech.join(', ')}</p>
      {running ? (
        <Panel title={`Analysing ${inv.file}: ${st || 'Running'}`}>
          <Bar v={p} />
        </Panel>
      ) : (
        <>
          <Panel>
            <div className="flex flex-wrap gap-3 items-center">
              <StatusPill status={f.execution_status} />
              <Badge s={f.finding_status} />
              <span className="flex-1">{f.summary}</span>
              {f.score !== null && f.score !== undefined && (
                <b className="font-mono">Raw signal {Math.round(f.score * 100)}%</b>
              )}
            </div>
            {f.error && <p className="text-bad text-xs mt-2">Error: {f.error}</p>}
          </Panel>

          <View inv={inv} finding={f} url={preview} />

          <div className="grid lg:grid-cols-2 gap-4">
            <Panel title="Models & components executed">
              {f.models_used?.length ? (
                <Rows data={f.models_used.map((m) => [m.model, `${m.status}${m.detail ? ' — ' + m.detail : ''}`])} />
              ) : (
                <p className="text-mute">No model execution records.</p>
              )}
            </Panel>
            <Panel title="Limitations & execution metadata">
              <Rows
                data={[
                  ['Execution status', f.execution_status],
                  ['Duration', f.duration_ms !== null && f.duration_ms !== undefined ? `${f.duration_ms} ms` : 'N/A'],
                  ['Started', f.started_at || 'N/A'],
                  ['Completed', f.completed_at || 'N/A'],
                ]}
              />
              {f.limitations?.length > 0 && (
                <ul className="list-disc pl-5 mt-3 space-y-1 text-xs text-mute">
                  {f.limitations.map((l, i) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              )}
              <Link to="/lead" className="btn mt-3">
                Open Lead Investigator
              </Link>
            </Panel>
          </div>
        </>
      )}
    </>
  );
}
