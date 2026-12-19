import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowDownRight,
  ArrowRight,
  Check,
  Clock3,
  Copy,
  Globe2,
  Image as ImageIcon,
  LoaderCircle,
  RotateCcw,
  Sparkles,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react';
import './style.css';

const API_BASE = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const MAX_FILE_SIZE = 10 * 1024 * 1024;
const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const HISTORY_KEY = 'flag-identifier-history';

function readHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
  } catch {
    return [];
  }
}

function App() {
  const fileInput = useRef(null);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [health, setHealth] = useState(null);
  const [history, setHistory] = useState(readHistory);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!file) {
      setPreviewUrl('');
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    let active = true;
    const checkHealth = async () => {
      try {
        const response = await fetch(`${API_BASE}/health`);
        if (!response.ok) throw new Error('Backend health check failed');
        const data = await response.json();
        if (active) setHealth(data);
      } catch {
        if (active) setHealth({ status: 'offline', model: { status: 'offline' } });
      }
    };
    checkHealth();
    const interval = window.setInterval(checkHealth, 20000);
    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
  }, [history]);

  const chooseFile = (candidate) => {
    if (!candidate) return;
    const extensionOk = /\.(jpe?g|png|webp)$/i.test(candidate.name);
    if (!ACCEPTED_TYPES.includes(candidate.type) && !extensionOk) {
      setError('That file type is not supported. Choose a JPG, PNG, or WEBP image.');
      return;
    }
    if (candidate.size > MAX_FILE_SIZE) {
      setError('This image is over 10 MB. Choose a smaller file.');
      return;
    }
    setError('');
    setResult(null);
    setFile(candidate);
  };

  const clearImage = () => {
    setFile(null);
    setResult(null);
    setError('');
    setCopied(false);
    if (fileInput.current) fileInput.current.value = '';
  };

  const identifyFlag = async (event) => {
    event.preventDefault();
    if (!file || busy) return;
    setBusy(true);
    setError('');
    setResult(null);
    const body = new FormData();
    body.append('file', file);
    try {
      const response = await fetch(`${API_BASE}/predict`, { method: 'POST', body });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || `Recognition failed (${response.status}).`);
      if (!data.country || !Array.isArray(data.predictions) || data.predictions.length === 0) {
        throw new Error('The model returned no predictions. Try another flag image.');
      }
      setResult(data);
      setHistory((previous) => [
        {
          id: `${Date.now()}-${data.country.code}`,
          country: data.country.country,
          emoji: data.country.emoji,
          confidence: data.country.confidence,
          createdAt: new Date().toISOString(),
        },
        ...previous,
      ].slice(0, 8));
    } catch (requestError) {
      setError(requestError.message || 'Could not connect to the recognition service. Check that the backend is running.');
    } finally {
      setBusy(false);
    }
  };

  const copyCountry = async () => {
    if (!result?.country?.country) return;
    try {
      await navigator.clipboard.writeText(result.country.country);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setError('Clipboard access is unavailable in this browser.');
    }
  };

  const startAnother = () => {
    clearImage();
    fileInput.current?.click();
  };

  const clearHistory = () => setHistory([]);
  const modelState = health?.model?.status || 'loading';
  const backendOnline = health?.status === 'ok';

  return (
    <div className="app-shell">
      <div className="ambient ambient-one" aria-hidden="true" />
      <div className="ambient ambient-two" aria-hidden="true" />
      <header className="topbar">
        <a className="brand" href="#top" aria-label="Flag Identifier home">
          <span className="brand-mark"><Globe2 size={19} strokeWidth={1.8} /></span>
          <span>Flag <span className="brand-light">Identifier</span></span>
        </a>
        <nav className="navigation" aria-label="Main navigation">
          <a href="#recognize">Recognition</a>
          <a href="#recent">Recent scans</a>
        </nav>
        <div className="service-status" title={health?.model?.detail || 'Checking the recognition service'}>
          <span className={`status-dot ${modelState === 'ready' ? 'is-ready' : modelState === 'error' || !backendOnline && health ? 'is-down' : 'is-pending'}`} />
          <span>{modelState === 'ready' ? 'AI ready' : modelState === 'error' ? 'Model unavailable' : !backendOnline && health ? 'Backend offline' : 'Connecting'}</span>
        </div>
      </header>

      <main id="top">
        <section className="intro content-width">
          <div className="intro-copy">
            <div className="eyebrow"><span className="eyebrow-line" /> IMAGE INTELLIGENCE <span>|</span> 195 COUNTRIES</div>
            <h1>Identify any country flag <span>with AI.</span></h1>
            <p className="intro-subtitle">Upload a flag image and discover its country instantly.</p>
            <a className="text-link" href="#recognize">Start identifying <ArrowDownRight size={16} /></a>
          </div>
          <div className="intro-aside" aria-label="AI model information">
            <div className="orbit-art" aria-hidden="true">
              <div className="orbit orbit-a" /><div className="orbit orbit-b" />
              <div className="orbit-core"><Sparkles size={24} /></div>
              <span className="orbit-point point-a" /><span className="orbit-point point-b" />
            </div>
            <div className="aside-caption"><span>POWERED BY</span><strong>OpenAI CLIP</strong></div>
            <span className="aside-model">openai/clip-vit-base-patch32</span>
          </div>
        </section>

        <section className="workspace content-width" id="recognize">
          <div className="workspace-heading">
            <div><span className="section-index">01</span><h2>Flag recognition</h2></div>
            <span className="privacy-note"><Activity size={14} /> Images are processed by your configured AI backend</span>
          </div>

          <div className="work-grid">
            <form className="upload-panel glass-panel" onSubmit={identifyFlag}>
              <div className="panel-topline"><span>IMAGE INPUT</span><span className="file-limit">MAX 10 MB</span></div>
              {!file ? (
                <div
                  className={`dropzone ${dragging ? 'is-dragging' : ''}`}
                  onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(event) => {
                    event.preventDefault();
                    setDragging(false);
                    chooseFile(event.dataTransfer.files?.[0]);
                  }}
                  onClick={() => fileInput.current?.click()}
                  onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') fileInput.current?.click(); }}
                  role="button"
                  tabIndex={0}
                  aria-label="Choose an image or drop one here"
                >
                  <input
                    ref={fileInput}
                    className="file-input"
                    aria-hidden="true"
                    tabIndex={-1}
                    type="file"
                    accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                    onChange={(event) => chooseFile(event.target.files?.[0])}
                  />
                  <span className="upload-symbol"><UploadCloud size={24} strokeWidth={1.7} /></span>
                  <strong>Drop your flag image here</strong>
                  <span className="drop-hint">or <span className="browse-link">browse files</span></span>
                  <span className="format-hint">JPG, JPEG, PNG or WEBP</span>
                </div>
              ) : (
                <div className="preview-wrap">
                  <img className="preview-image" src={previewUrl} alt="Selected flag for recognition" />
                  <div className="preview-overlay">
                    <div className="file-meta"><span className="preview-file-icon"><ImageIcon size={16} /></span><span><strong>{file.name}</strong><small>{(file.size / (1024 * 1024)).toFixed(2)} MB · Ready to analyze</small></span></div>
                    <button className="icon-button remove-button" type="button" title="Remove image" aria-label="Remove image" onClick={clearImage}><X size={17} /></button>
                  </div>
                </div>
              )}
              {error && <div className="error-message" role="alert">{error}</div>}
              <div className="upload-actions">
                <button className="button button-primary identify-button" type="submit" disabled={!file || busy}>
                  {busy ? <><LoaderCircle className="spin" size={17} /> Analyzing image</> : <>Identify flag <ArrowRight size={17} /></>}
                </button>
                <button className="button button-quiet" type="button" onClick={clearImage} disabled={!file && !result}><X size={15} /> Clear image</button>
              </div>
              <div className="model-footnote"><span className={`mini-status ${modelState === 'ready' ? 'is-ready' : modelState === 'error' || !backendOnline && health ? 'is-down' : ''}`} />{health?.model?.detail || 'Checking AI model status…'}</div>
            </form>

            <aside className="side-column">
              <div className="how-panel glass-panel">
                <div className="panel-topline"><span>HOW IT WORKS</span><span className="tiny-orbit"><Sparkles size={13} /></span></div>
                <ol className="steps-list">
                  <li><span>01</span><div><strong>Upload a flag</strong><small>Choose a clear image in any supported format.</small></div></li>
                  <li><span>02</span><div><strong>AI compares patterns</strong><small>CLIP scores the image against 195 country flags.</small></div></li>
                  <li><span>03</span><div><strong>See the closest matches</strong><small>Review the leading country predictions.</small></div></li>
                </ol>
                <div className="model-badge"><span className="badge-glyph"><Sparkles size={14} /></span><span><strong>Vision model</strong><small>CLIP - zero-shot classification</small></span><span className={`badge-dot ${modelState === 'ready' ? 'is-ready' : modelState === 'error' ? 'is-down' : ''}`} /></div>
              </div>
              <div className="history-panel glass-panel" id="recent">
                <div className="history-heading"><div className="panel-topline"><span><Clock3 size={13} /> RECENT SCANS</span><span>{history.length.toString().padStart(2, '0')}</span></div>
                  {history.length > 0 && <button className="clear-history" type="button" onClick={clearHistory} title="Clear recognition history"><Trash2 size={13} /> Clear</button>}
                </div>
                {history.length ? (
                  <ul className="history-list">{history.slice(0, 4).map((item) => (
                    <li key={item.id}><span className="history-emoji">{item.emoji}</span><span className="history-country">{item.country}<small>{new Date(item.createdAt).toLocaleDateString()}</small></span><span className="history-confidence">{Number(item.confidence).toFixed(1)}%</span></li>
                  ))}</ul>
                ) : <p className="empty-history">Your recognized flags will appear here.</p>}
              </div>
            </aside>
          </div>

          {result && (
            <section className="result-panel glass-panel" aria-live="polite">
              <div className="result-heading"><div><span className="section-index">02</span><h2>Recognition result</h2></div><span className="result-status"><span className="status-dot is-ready" /> MATCH FOUND</span></div>
              <div className="result-content">
                <div className="result-main">
                  <div className="result-image-frame"><img src={previewUrl} alt={`Uploaded flag image identified as ${result.country.country}`} /></div>
                  <div className="result-country-block"><span className="result-kicker">COUNTRY IDENTIFIED</span><div className="country-name"><span className="country-emoji">{result.country.emoji}</span><h3>{result.country.country}</h3></div><div className="result-actions"><button className="button button-secondary" type="button" onClick={copyCountry}>{copied ? <Check size={15} /> : <Copy size={15} />}{copied ? 'Copied' : 'Copy country name'}</button><button className="button button-secondary" type="button" onClick={startAnother}><RotateCcw size={15} /> Identify another</button></div></div>
                  <div className="confidence-block"><div className="confidence-ring" style={{ '--score': `${Math.min(Number(result.country.confidence), 100)}%` }}><div><strong>{Number(result.country.confidence).toFixed(1)}<small>%</small></strong><span>MODEL SCORE</span></div></div><p>{result.confidence_note || 'Model-relative score across candidate countries.'}</p></div>
                </div>
                <div className="predictions-block"><div className="predictions-title"><span>TOP PREDICTIONS</span><span>MODEL SCORE</span></div>
                  <ol className="prediction-list">{result.predictions.slice(0, 5).map((prediction, index) => (
                    <li key={prediction.code} className={index === 0 ? 'leading-prediction' : ''}><span className="prediction-rank">0{index + 1}</span><span className="prediction-emoji">{prediction.emoji}</span><span className="prediction-country">{prediction.country}</span><div className="score-track"><span style={{ width: `${Math.min(Number(prediction.confidence), 100)}%` }} /></div><span className="prediction-score">{Number(prediction.confidence).toFixed(2)}%</span></li>
                  ))}</ol>
                </div>
              </div>
              <div className="result-disclaimer">Scores are softmax-normalized against the 195 candidate labels and are not calibrated probabilities. <span>Model: {result.model}</span></div>
            </section>
          )}
        </section>
      </main>

      <footer className="footer content-width"><a className="brand footer-brand" href="#top"><span className="brand-mark"><Globe2 size={16} /></span><span>Flag <span className="brand-light">Identifier</span></span></a><span>AI-assisted flag recognition</span><span>Designed for discovery <span className="footer-star">*</span></span></footer>
    </div>
  );
}

export default App;
