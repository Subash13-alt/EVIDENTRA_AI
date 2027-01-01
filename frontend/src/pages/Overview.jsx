import { Link } from '../components/Link';
import { BarChart, Bar as B, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend } from 'recharts';
import { useStore } from '../store';
import { AGENTS } from '../data/mock';
import { Panel, Bar, Badge, StatusPill } from '../components/ui';

export function Activity() {
  const { progress, agentStatus, offline, inv } = useStore();
  if (!inv) {
    return (
      <Panel title="Live investigation activity">
        <p className="text-mute">
          No investigations yet. <Link className="text-cy underline" to="/new">Start a new investigation</Link>.
        </p>
      </Panel>
    );
  }
  return (
    <Panel title={'Live investigation activity: ' + inv.id}>
      {AGENTS.map((a) => {
        const st = agentStatus(a.id);
        const p = progress(a.id);
        const active = st === 'Pending' || st === 'Running';
        return (
          <Link key={a.id} to={'/agents/' + a.id} className="grid grid-cols-[11rem_1fr_8rem] items-center gap-3 py-2 hover:text-cy">
            <span>{a.name}</span>
            <Bar v={p ?? 0} s={st === 'Failed' ? 'bad' : st === 'Completed' ? 'ok' : undefined} />
            <span className={'text-right text-xs ' + (active ? 'text-cy animate-pulse' : 'text-mute')}>
              {offline.includes(a.id) && st === null ? 'Disabled' : st === null ? 'Not required' : st}
            </span>
          </Link>
        );
      })}
    </Panel>
  );
}

export default function Overview() {
  const { list, offline, inv, health, backendError } = useStore();
  const n = (v) => list.filter((i) => i.verdict === v).length;
  const chart = ['image', 'video', 'audio', 'document', 'text'].map((t) => ({
    type: t,
    ...Object.fromEntries(
      [
        ['Authentic', 'ok'],
        ['Suspicious', 'bad'],
        ['Inconclusive', 'warn'],
      ].map(([k, v]) => [k, list.filter((i) => i.type === t && i.verdict === v).length])
    ),
  }));

  const ollamaOk = health?.ollama?.running;
  const imgModelOk = health?.models?.image_detector?.available;
  const audModelOk = health?.models?.audio_detector?.available;

  return (
    <>
      <div className="panel grid grid-cols-2 md:grid-cols-5 gap-3">
        {[
          ['Total investigations', list.length],
          ['Authentic', n('ok'), 'text-ok'],
          ['Suspicious', n('bad'), 'text-bad'],
          ['Inconclusive', n('warn'), 'text-warn'],
          ['Enabled agents', AGENTS.length - offline.length, 'text-cy'],
        ].map(([k, v, c]) => (
          <div key={k}>
            <div className={'text-3xl font-mono ' + (c ?? '')}>{v}</div>
            <div className="text-mute">{k}</div>
          </div>
        ))}
      </div>
      <div className="grid xl:grid-cols-2 gap-4">
        <Activity />
        <Panel title="Assessments by modality">
          <ResponsiveContainer height={240}>
            <BarChart data={chart}>
              <XAxis dataKey="type" stroke="#8494ad" />
              <YAxis allowDecimals={false} stroke="#8494ad" width={24} />
              <Tooltip contentStyle={{ background: '#0d1729', border: '1px solid #1d2d4a' }} cursor={{ fill: '#1d2d4a55' }} />
              <Legend />
              <B dataKey="Authentic" stackId="a" fill="#3fbf7f" />
              <B dataKey="Suspicious" stackId="a" fill="#e5555f" />
              <B dataKey="Inconclusive" stackId="a" fill="#e2a93b" />
            </BarChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title="Recent investigations">
          {list.length === 0 ? (
            <p className="text-mute">No investigations stored in SQLite yet. Submit media or a claim to begin.</p>
          ) : (
            list.slice(0, 5).map((i) => (
              <Link key={i.id} to={'/report/' + i.id} className="flex justify-between items-center gap-3 py-2 border-b border-line hover:text-cy">
                <span className="truncate">{i.file}</span>
                <div className="flex items-center gap-2 shrink-0">
                  <StatusPill status={i.status} />
                  <Badge s={i.verdict} verdict />
                </div>
              </Link>
            ))
          )}
        </Panel>
        <Panel title="Agent activity timeline">
          {inv?.audit?.length ? (
            inv.audit.map((a) => (
              <p key={a.hash} className="border-l border-cy pl-3 py-1">
                <span className="text-mute">{new Date(a.time).toLocaleTimeString()} </span>
                <span className="break-all">{a.action}</span>
              </p>
            ))
          ) : (
            <p className="text-mute">No active audit events. Start an investigation to record its hash-chained timeline.</p>
          )}
          <h3 className="font-semibold mt-4">System health</h3>
          {backendError ? (
            <p className="text-bad">Backend disconnected: {backendError}</p>
          ) : (
            <p className="text-mute">
              Ollama: {ollamaOk ? 'Connected' : 'Offline'} | Image model: {imgModelOk ? 'Ready' : 'Model Unavailable'} | Audio ONNX:{' '}
              {audModelOk ? 'Ready' : 'Model Unavailable'} | RAG: {health?.datasets?.knowledge_base?.bm25_ready ? (health?.datasets?.knowledge_base?.faiss_ready ? 'BM25+FAISS Ready' : 'BM25 Ready') : 'Not Indexed'} | Device: {health?.gpu?.cuda_available ? `${health.gpu.gpu_name} (${health.gpu.vram_gb} GB)` : 'CPU'}
            </p>
          )}
        </Panel>
      </div>
    </>
  );
}
