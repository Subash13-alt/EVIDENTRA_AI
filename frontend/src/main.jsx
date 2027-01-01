import {createRoot} from 'react-dom/client';import {HashRouter,MemoryRouter,Routes,Route,Navigate} from 'react-router-dom';
import './index.css';import {Provider} from './store';import Layout from './components/Layout';
import Overview from './pages/Overview';import New from './pages/New';import Agent from './pages/agents/Agent';import Lead from './pages/Lead';import {Vault,History,Report,Settings} from './pages/Records';
// Sandboxed previews (about:srcdoc, blob:) have no usable base URL, so keep routes in memory there.
const Router=['http:','https:','file:'].includes(location.protocol)?HashRouter:MemoryRouter;
createRoot(document.getElementById('root')).render(<Provider><Router><Layout><Routes>
<Route path="/" element={<Overview/>}/><Route path="/new" element={<New/>}/><Route path="/agents/:id" element={<Agent/>}/><Route path="/lead" element={<Lead/>}/><Route path="/vault" element={<Vault/>}/><Route path="/history" element={<History/>}/><Route path="/report/:id" element={<Report/>}/><Route path="/settings" element={<Settings/>}/><Route path="*" element={<Navigate to="/"/>}/>
</Routes></Layout></Router></Provider>);
