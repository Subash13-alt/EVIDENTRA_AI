import { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { api, mediaUrl } from './services/api';

const C = createContext();
export const useStore = () => useContext(C);

const loadOffline = () => {
  try {
    const parsed = JSON.parse(localStorage.getItem('evidentra_offline') || '[]');
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
};

export function Provider({ children }) {
  const [list, setList] = useState([]);
  const [currentId, setCurrentId] = useState(() => localStorage.getItem('evidentra_current') || '');
  const [currentDetail, setCurrentDetail] = useState(null);
  const [offline, setOffline] = useState(loadOffline);
  const [previews, setPreviews] = useState({});
  const [health, setHealth] = useState(null);
  const [backendError, setBackendError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    try {
      localStorage.setItem('evidentra_offline', JSON.stringify(offline));
    } catch {
      // ignore storage errors
    }
  }, [offline]);

  useEffect(() => {
    if (currentId) {
      try {
        localStorage.setItem('evidentra_current', currentId);
      } catch {
        // ignore storage errors
      }
    }
  }, [currentId]);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.getHealth();
      setHealth(h);
      setBackendError('');
    } catch (err) {
      setBackendError(err.message || 'Backend unreachable');
    }
  }, []);

  const refreshList = useCallback(async () => {
    try {
      const items = await api.listInvestigations();
      setList(items);
      setBackendError('');
      setCurrentId((prev) => (prev && items.some((x) => x.id === prev) ? prev : items[0]?.id || ''));
    } catch (err) {
      setBackendError(err.message || 'Backend unreachable');
    } finally {
      setLoading(false);
    }
  }, []);

  const refreshCurrent = useCallback(async (id) => {
    if (!id) {
      setCurrentDetail(null);
      return;
    }
    try {
      const detail = await api.getInvestigation(id);
      setCurrentDetail(detail);
      setList((prev) => {
        const exists = prev.some((x) => x.id === detail.id);
        return exists ? prev.map((x) => (x.id === detail.id ? detail : x)) : [detail, ...prev];
      });
    } catch {
      // leave previous state if transient
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    refreshList();
  }, [refreshHealth, refreshList]);

  useEffect(() => {
    if (currentId) refreshCurrent(currentId);
    else setCurrentDetail(null);
  }, [currentId, refreshCurrent]);

  const inv = currentDetail && currentDetail.id === currentId
    ? currentDetail
    : list.find((i) => i.id === currentId) || list[0] || null;

  const isActiveRun = inv && (inv.status === 'Pending' || inv.status === 'Running');

  useEffect(() => {
    if (!isActiveRun || !inv?.id) return;
    const t = setInterval(() => {
      refreshCurrent(inv.id);
      refreshList();
    }, 1200);
    return () => clearInterval(t);
  }, [isActiveRun, inv?.id, refreshCurrent, refreshList]);

  const agentStatus = (agentId, item = inv) => {
    if (!item || !item.agents?.includes(agentId)) return null;
    return item.agent_statuses?.[agentId] || 'Pending';
  };

  const progress = (agentId, item = inv) => {
    const st = agentStatus(agentId, item);
    if (!st) return null;
    if (st === 'Pending') return 10;
    if (st === 'Running') return 55;
    return 100;
  };

  const done = (item = inv) => {
    if (!item) return true;
    return !['Pending', 'Running'].includes(item.status);
  };

  async function start({ file, claim, url, asDocument }) {
    const created = await api.createInvestigation({ file, claim, offline, asDocument });
    if (url) setPreviews((p) => ({ ...p, [created.id]: url }));
    setList((prev) => [created, ...prev]);
    setCurrentId(created.id);
    setCurrentDetail(created);
    return created;
  }

  async function review(action, verdict, note) {
    if (!inv) return;
    const updated = await api.submitReview(inv.id, { action, verdict, note });
    setCurrentDetail(updated);
    setList((prev) => prev.map((i) => (i.id === updated.id ? updated : i)));
  }

  const toggle = (a) =>
    setOffline((prev) => (prev.includes(a) ? prev.filter((x) => x !== a) : [...prev, a]));

  const preview = inv ? previews[inv.id] || mediaUrl(inv.media_url) : null;

  return (
    <C.Provider
      value={{
        list,
        inv,
        offline,
        health,
        backendError,
        loading,
        preview,
        agentStatus,
        progress,
        done,
        start,
        review,
        open: (id) => setCurrentId(id),
        toggle,
        refreshHealth,
        refreshList,
        refreshCurrent,
      }}
    >
      {children}
    </C.Provider>
  );
}
