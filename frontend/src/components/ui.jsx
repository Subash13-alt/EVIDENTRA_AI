import { VERDICT, LABEL, EXEC_STATUS_TONE } from '../data/mock';

export const tone = {
  ok: 'text-ok border-ok/50 bg-ok/10',
  bad: 'text-bad border-bad/50 bg-bad/10',
  warn: 'text-warn border-warn/50 bg-warn/10',
};

export const Badge = ({ s, verdict }) => (
  <span className={`inline-block border rounded-sm px-2 text-xs whitespace-nowrap ${tone[s] || tone.warn}`}>
    {(verdict ? VERDICT : LABEL)[s] || s}
  </span>
);

export const StatusPill = ({ status }) => (
  <span
    className={`inline-block border rounded-sm px-2 text-xs whitespace-nowrap ${
      EXEC_STATUS_TONE[status] || EXEC_STATUS_TONE.Pending
    }`}
  >
    {status || 'Pending'}
  </span>
);

export const Panel = ({ title, children, className = '' }) => (
  <section className={'panel ' + className}>
    {title && <h2 className="font-semibold mb-3">{title}</h2>}
    {children}
  </section>
);

export const Bar = ({ v, s }) => (
  <div className="h-1.5 bg-line">
    <div
      className={'h-full transition-all ' + (s === 'bad' ? 'bg-bad' : s === 'ok' ? 'bg-ok' : 'bg-cy')}
      style={{ width: (v ?? 0) + '%' }}
    />
  </div>
);

export const Rows = ({ data }) => (
  <dl className="divide-y divide-line">
    {data.map(([k, v]) => (
      <div key={k} className="flex justify-between gap-4 py-1.5">
        <dt className="text-mute">{k}</dt>
        <dd className={'text-right break-all ' + (v === 'UNKNOWN' ? 'text-warn' : '')}>{String(v ?? 'N/A')}</dd>
      </div>
    ))}
  </dl>
);
