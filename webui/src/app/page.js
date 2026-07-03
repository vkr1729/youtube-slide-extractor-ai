"use client";

import { useState, useRef, useEffect } from 'react';

export default function Home() {
  const [url, setUrl] = useState('');
  const [liteMode, setLiteMode] = useState(false);
  const [loading, setLoading] = useState(false);
  const [logs, setLogs] = useState('');
  const terminalRef = useRef(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!url) return;

    setLoading(true);
    setLogs('');
    
    try {
      const response = await fetch('/api/extract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, liteMode }),
      });

      if (!response.body) throw new Error("No response body");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const text = decoder.decode(value, { stream: true });
        setLogs((prev) => prev + text);
      }
    } catch (err) {
      setLogs((prev) => prev + `\n[Error: ${err.message}]`);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (terminalRef.current) {
      terminalRef.current.scrollTop = terminalRef.current.scrollHeight;
    }
  }, [logs]);

  return (
    <>
      <div className="bg-blob blob-1"></div>
      <div className="bg-blob blob-2"></div>
      
      <main className="container">
        <header>
          <h1>Slide Extractor AI</h1>
          <p className="subtitle">Transform any YouTube video into a pristine, searchable PDF deck.</p>
        </header>

        <div className="glass-card">
          <form onSubmit={handleSubmit}>
            <div className="input-group">
              <label>YouTube URL or Playlist</label>
              <input 
                type="text" 
                placeholder="https://www.youtube.com/watch?v=..." 
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                disabled={loading}
                required
              />
            </div>

            <div className="toggle-wrapper">
              <div className="toggle-info">
                <h3>High-Quality Mode</h3>
                <p>AI Super-Resolution & Heavy SSIM Deduplication</p>
              </div>
              <label className="switch">
                <input 
                  type="checkbox" 
                  checked={!liteMode} 
                  onChange={(e) => setLiteMode(!e.target.checked)}
                  disabled={loading}
                />
                <span className="slider"></span>
              </label>
            </div>

            <button type="submit" className="btn-submit" disabled={loading || !url}>
              {loading ? (
                <>
                  <svg className="animate-spin" width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M12 4V2M12 22V20M4 12H2M22 12H20M5.31802 5.31802L3.90381 3.90381M18.682 18.682L20.0962 20.0962M5.31802 18.682L3.90381 20.0962M18.682 5.31802L20.0962 3.90381" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"/>
                  </svg>
                  Processing...
                </>
              ) : 'Extract Slides'}
            </button>
          </form>
        </div>

        <div className={`terminal ${logs ? 'visible' : ''}`}>
          <div className="terminal-header">
            <div className="dot red"></div>
            <div className="dot yellow"></div>
            <div className="dot green"></div>
          </div>
          <div className="terminal-body" ref={terminalRef}>
            {logs}
          </div>
        </div>
      </main>
    </>
  );
}
