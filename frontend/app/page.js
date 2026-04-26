"use client";

import { useState, useEffect } from 'react';

const API_URL = "http://127.0.0.1:8000";

export default function LiveMonitor() {
  const [status, setStatus] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState(null);

  const fetchStatus = async () => {
    try {
      const resStatus = await fetch(`${API_URL}/status`);
      const dataStatus = await resStatus.json();
      setStatus(dataStatus);

      const resMetrics = await fetch(`${API_URL}/metrics`);
      const dataMetrics = await resMetrics.json();
      setMetrics(dataMetrics);
      setError(null);
    } catch (err) {
      setError("Cannot connect to the FastAPI backend.");
    }
  };

  useEffect(() => {
    fetchStatus();
    const interval = setInterval(fetchStatus, 1000);
    return () => clearInterval(interval);
  }, []);

  const handleAction = async (action) => {
    try {
      await fetch(`${API_URL}/${action}`, { method: 'POST' });
      fetchStatus();
    } catch (err) {
      console.error(err);
    }
  };

  if (error) {
    return (
      <div className="glass-panel" style={{ textAlign: 'center', padding: '50px' }}>
        <h2 style={{ color: 'var(--state-fatigued)' }}>Connection Error</h2>
        <p style={{ marginTop: '10px' }}>{error}</p>
        <p style={{ color: 'var(--text-muted)' }}>Make sure the server is running: <code>python api/server.py</code></p>
      </div>
    );
  }

  if (!status) return <div>Loading...</div>;

  const isRunning = status.pipeline_running;
  const pred = status.latest_prediction || {};
  const currentState = pred.state || "Unknown";
  const stateClass = `text-${currentState.toLowerCase()}`;
  const ringClass = `ring-${currentState.toLowerCase()}`;

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '30px' }}>
        <h1 style={{ fontSize: '32px' }}>Live Monitor</h1>
        <div style={{ display: 'flex', gap: '15px' }}>
          <button 
            className={`glass-btn ${isRunning ? 'active' : ''}`}
            onClick={() => handleAction('start')}
            disabled={isRunning}
            style={{ opacity: isRunning ? 0.5 : 1 }}
          >
            Start Pipeline
          </button>
          <button 
            className="glass-btn"
            onClick={() => handleAction('stop')}
            disabled={!isRunning}
            style={{ opacity: !isRunning ? 0.5 : 1, borderColor: isRunning ? 'var(--state-fatigued)' : '' }}
          >
            Stop Pipeline
          </button>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '30px' }}>
        {/* Main Cognitive Indicator */}
        <div className={`glass-panel ${ringClass}`} style={{ 
          display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
          minHeight: '400px', borderWidth: '2px'
        }}>
          {isRunning && (
            <div style={{ marginBottom: '20px', width: '100%', maxWidth: '400px', borderRadius: '10px', overflow: 'hidden', border: '2px solid var(--glass-border)' }}>
              <img 
                src={`${API_URL}/video_feed`} 
                alt="Live Camera Feed" 
                style={{ width: '100%', height: 'auto', display: 'block' }} 
              />
            </div>
          )}
          <h2 style={{ color: 'var(--text-muted)', marginBottom: '10px' }}>Current State</h2>
          <div className={stateClass} style={{ fontSize: '48px', fontWeight: '900', letterSpacing: '1px' }}>
            {currentState.toUpperCase()}
          </div>
          {pred.sentiment && (
            <div style={{ marginTop: '15px', fontSize: '18px', background: 'var(--glass-bg)', padding: '5px 15px', borderRadius: '20px' }}>
              Sentiment: <strong>{pred.sentiment}</strong>
            </div>
          )}
        </div>

        {/* Insight & Recommendation */}
        <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
          <h2 style={{ color: 'var(--text-muted)', marginBottom: '20px' }}>Actionable Input</h2>
          <div style={{ fontSize: '24px', fontWeight: 'bold', marginBottom: '30px' }}>
            "{pred.recommendation || 'Waiting for data...'}"
          </div>
          
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
              <span>Confidence Level</span>
              <span>{Math.round((pred.confidence || 0) * 100)}%</span>
            </div>
            <div style={{ height: '8px', background: 'var(--glass-border)', borderRadius: '4px', overflow: 'hidden' }}>
              <div style={{ 
                height: '100%', 
                width: `${Math.round((pred.confidence || 0) * 100)}%`,
                background: 'var(--state-normal)',
                transition: 'width 0.5s ease-out'
              }}></div>
            </div>
          </div>
        </div>
      </div>

      {/* Metrics Row */}
      {metrics && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '20px', marginTop: '30px' }}>
          <div className="glass-panel" style={{ textAlign: 'center' }}>
            <h3 style={{ fontSize: '14px', color: 'var(--text-muted)' }}>Status</h3>
            <p className="pulse-anim" style={{ fontSize: '24px', color: isRunning ? 'var(--state-focused)' : 'var(--state-fatigued)', marginTop: '5px' }}>
              {isRunning ? 'Running' : 'Stopped'}
            </p>
          </div>
          <div className="glass-panel" style={{ textAlign: 'center' }}>
            <h3 style={{ fontSize: '14px', color: 'var(--text-muted)' }}>Frames Processed</h3>
            <p style={{ fontSize: '24px', marginTop: '5px' }}>{status.total_frames || 0}</p>
          </div>
          <div className="glass-panel" style={{ textAlign: 'center' }}>
            <h3 style={{ fontSize: '14px', color: 'var(--text-muted)' }}>Avg Confidence</h3>
            <p style={{ fontSize: '24px', marginTop: '5px' }}>{(metrics.avg_confidence * 100).toFixed(1)}%</p>
          </div>
          <div className="glass-panel" style={{ textAlign: 'center' }}>
            <h3 style={{ fontSize: '14px', color: 'var(--text-muted)' }}>Session UpTime</h3>
            <p style={{ fontSize: '24px', marginTop: '5px' }}>{Math.floor((metrics.session_duration_seconds || 0) / 60)}m {((metrics.session_duration_seconds || 0) % 60).toFixed(0)}s</p>
          </div>
        </div>
      )}
    </div>
  );
}
