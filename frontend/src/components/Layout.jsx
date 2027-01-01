import { NavLink } from '../components/Link';
import { useState } from 'react';
import { useLocation } from 'react-router-dom';
import { motion } from 'framer-motion';
import * as I from 'lucide-react';
import { AGENTS } from '../data/mock';
import { useStore } from '../store';
import { API_BASE } from '../services/api';

const icons = {
  image: I.Image,
  video: I.Video,
  audio: I.AudioLines,
  document: I.FileSearch,
  claim: I.MessageSquareQuote,
  metadata: I.FileCode,
  source: I.ScanSearch,
};

export const NAV = [
  ['/', 'Overview', I.LayoutDashboard],
  ['/new', 'New Investigation', I.FilePlus],
  ...AGENTS.map((a) => ['/agents/' + a.id, a.name + ' Agent', icons[a.id], a.id]),
  ['/lead', 'Lead Investigator', I.Network],
  ['/vault', 'Evidence Vault', I.Lock],
  ['/history', 'Investigation History', I.History],
  ['/settings', 'Settings', I.Settings],
];

export default function Layout({ children }) {
  const [wide, setWide] = useState(() => innerWidth > 900);
  const [menu, setMenu] = useState(null);
  const { inv, done, offline, backendError, health } = useStore();
  const path = useLocation().pathname;
  const title = NAV.find((n) => n[0] === path)?.[1] ?? 'Forensic Report';

  return (
    <div className="flex min-h-screen">
      <aside className={`sticky top-0 h-screen overflow-y-auto shrink-0 border-r border-line bg-panel print:hidden ${wide ? 'w-64' : 'w-14'}`}>
        <button className="flex gap-2 items-center p-4 w-full" onClick={() => setWide(!wide)} aria-label="Toggle sidebar">
          <I.ShieldCheck className="text-cy shrink-0" />
          {wide && (
            <span className="text-left font-semibold tracking-wide">
              EVIDENTRA AI<small className="block text-mute font-normal">Team NEXOVATORS</small>
            </span>
          )}
        </button>
        <nav>
          {NAV.map(([to, label, Icon, agent]) => (
            <NavLink
              key={to}
              to={to}
              end
              title={label}
              className={({ isActive }) =>
                `flex items-center gap-3 px-4 py-2 border-l-2 ${
                  isActive ? 'border-cy bg-cy/10' : 'border-transparent text-mute hover:text-white'
                }`
              }
            >
              <Icon size={16} className="shrink-0" />
              {wide && <span className="flex-1 truncate">{label}</span>}
              {agent && (
                <i
                  title={offline.includes(agent) ? 'Disabled in Settings' : 'Enabled'}
                  className={`size-1.5 rounded-full shrink-0 ${offline.includes(agent) ? 'bg-mute' : 'bg-ok'}`}
                />
              )}
            </NavLink>
          ))}
        </nav>
      </aside>
      <div className="flex-1 min-w-0">
        <header className="relative flex flex-wrap gap-3 items-center border-b border-line px-5 py-3 print:hidden">
          <h1 className="text-lg font-semibold mr-auto">{title}</h1>
          <span className="font-mono text-mute">{inv?.id || 'No active case'}</span>
          <span className={backendError ? 'text-bad' : done() ? 'text-ok' : 'text-cy'}>
            {backendError ? 'Backend offline' : !inv ? 'Ready for intake' : done() ? 'Investigation complete' : 'Analysis running'}
          </span>
          <button className="btn" aria-label="Notifications" onClick={() => setMenu(menu === 'n' ? null : 'n')}>
            <I.Bell size={15} />
          </button>
          <button className="btn" onClick={() => setMenu(menu === 'u' ? null : 'u')}>
            <I.User size={15} />Analyst
          </button>
          {menu && (
            <div className="panel absolute right-5 top-14 z-10 w-72">
              {menu === 'n' ? (
                inv ? (
                  <>
                    {inv.id}: {done() ? `${inv.status}, review ${inv.review.toLowerCase()}` : 'agents are running'}
                  </>
                ) : (
                  <>No investigations recorded yet.</>
                )
              ) : (
                <>
                  Local Forensic Analyst
                  <p className="text-mute text-xs mt-1">
                    API: {API_BASE} | Compute: {health?.gpu?.cuda_available ? health.gpu.gpu_name : 'CPU'}
                  </p>
                </>
              )}
            </div>
          )}
        </header>
        {backendError && (
          <p className="px-5 py-1.5 text-bad bg-bad/10 text-xs">
            BACKEND DISCONNECTED ({API_BASE}): {backendError}. Start FastAPI (`uvicorn app.main:app`) to run investigations.
          </p>
        )}
        <motion.main key={path} initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="p-5 space-y-4">
          {children}
        </motion.main>
      </div>
    </div>
  );
}
