import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Upload } from 'lucide-react';
import { useStore } from '../store';
import { sha256 } from '../services/api';
import { Panel, Rows } from '../components/ui';

const TYPES = {
  png: 'image',
  jpg: 'image',
  jpeg: 'image',
  webp: 'image',
  mp4: 'video',
  mov: 'video',
  avi: 'video',
  mkv: 'video',
  wav: 'audio',
  mp3: 'audio',
  flac: 'audio',
  ogg: 'audio',
  m4a: 'audio',
  pdf: 'document',
  docx: 'document',
};

export default function New() {
  const { start } = useStore();
  const go = useNavigate();
  const [f, setF] = useState(null);
  const [claim, setClaim] = useState('');
  const [asDocument, setAsDocument] = useState(false);
  const [err, setErr] = useState('');
  const [busy, setBusy] = useState(false);

  async function pick(file) {
    if (!file) return;
    const ext = file.name.split('.').pop().toLowerCase();
    const type = TYPES[ext];
    if (!type) {
      return setErr('Unsupported format. Use PNG, JPG, WEBP, MP4, MOV, AVI, MKV, WAV, MP3, FLAC, OGG, M4A, PDF or DOCX.');
    }
    if (file.size > 100e6) return setErr('File is over the 100 MB upload limit.');
    setErr('');
    setF(null);
    setBusy(true);
    try {
      setF({
        file,
        type,
        url: URL.createObjectURL(file),
        hash: await sha256(await file.arrayBuffer()),
      });
    } catch {
      setErr('Could not compute local SHA-256 hash. Open the app on localhost or HTTPS.');
    }
    setBusy(false);
  }

  async function run() {
    setErr('');
    setBusy(true);
    try {
      await start({ file: f?.file ?? null, claim, url: f?.url ?? null, asDocument: f?.type === 'image' && asDocument });
      go('/lead');
    } catch (e) {
      setErr(e.message || 'Failed to submit investigation.');
      setBusy(false);
    }
  }

  return (
    <div className="grid lg:grid-cols-2 gap-4">
      <Panel title="Add evidence">
        <label
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            pick(e.dataTransfer.files[0]);
          }}
          className="block border border-dashed border-line hover:border-cy p-10 text-center cursor-pointer focus-within:border-cy"
        >
          <Upload className="mx-auto text-cy mb-2" />
          Drop a file here or choose one
          <p className="text-mute text-xs">Image, video, audio or document</p>
          <input
            type="file"
            className="sr-only"
            accept={Object.keys(TYPES)
              .map((x) => '.' + x)
              .join(',')}
            onChange={(e) => pick(e.target.files[0])}
          />
        </label>
        <textarea
          className="field w-full mt-3"
          rows="3"
          placeholder="Text claim (required if no file is attached, optional with media)"
          value={claim}
          onChange={(e) => setClaim(e.target.value)}
        />
        {f?.type === 'image' && (
          <label className="flex items-center gap-2 mt-3 text-xs text-mute cursor-pointer">
            <input type="checkbox" checked={asDocument} onChange={(e) => setAsDocument(e.target.checked)} />
            Analyse this image as a scanned/photographed document (Document Forensics Agent)
          </label>
        )}
        {err && (
          <p role="alert" className="text-bad mt-2">
            {err}
          </p>
        )}
        <button className="btn mt-3 bg-cy/15" disabled={busy || (!f && !claim.trim())} onClick={run}>
          {busy ? 'Submitting…' : 'Start investigation'}
        </button>
      </Panel>
      <Panel title="File preview">
        {!f ? (
          <p className="text-mute">No file selected.</p>
        ) : (
          <>
            {f.type === 'image' && <img src={f.url} alt="Preview" className="max-h-64 mb-3" />}
            {f.type === 'video' && <video src={f.url} controls className="max-h-64 mb-3 w-full" />}
            {f.type === 'audio' && <audio src={f.url} controls className="mb-3 w-full" />}
            <Rows
              data={[
                ['Name', f.file.name],
                ['Size', (f.file.size / 1024).toFixed(1) + ' KB'],
                ['Type', f.type],
                ['SHA-256 (computed locally)', f.hash],
              ]}
            />
          </>
        )}
      </Panel>
    </div>
  );
}
