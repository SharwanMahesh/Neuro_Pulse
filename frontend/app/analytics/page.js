"use client";

import { useState, useEffect } from 'react';
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from 'recharts';

const API_URL = "http://127.0.0.1:8000";

export default function Analytics() {
  const [summary, setSummary] = useState(null);
  const [trends, setTrends] = useState(null);
  const [insights, setInsights] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function fetchData() {
      try {
        const [sumRes, trnRes, insRes] = await Promise.all([
          fetch(`${API_URL}/analytics/summary`),
          fetch(`${API_URL}/analytics/trends`),
          fetch(`${API_URL}/analytics/insights`)
        ]);
        
        const sumData = await sumRes.json();
        const trnData = await trnRes.json();
        const insData = await insRes.json();

        if (sumData.error) throw new Error(sumData.error);

        setSummary(sumData);
        
        // Transform trends for recharts
        const rawTrends = trnData.trends || {};
        const formattedTrends = Object.keys(rawTrends).map(date => {
          return {
            date,
            Focused: rawTrends[date].Focused || 0,
            Normal: rawTrends[date].Normal || 0,
            Overloaded: rawTrends[date].Overloaded || 0,
            Fatigued: rawTrends[date].Fatigued || 0
          };
        });
        setTrends(formattedTrends);
        setInsights(insData);
      } catch (err) {
        setError(err.message || "Failed to load analytics data.");
      }
    }
    fetchData();
  }, []);

  if (error) {
    return (
      <div className="glass-panel" style={{ textAlign: 'center', padding: '50px' }}>
        <h2 style={{ color: 'var(--state-fatigued)' }}>Not Ready Yet</h2>
        <p style={{ marginTop: '10px' }}>{error}</p>
        <p style={{ color: 'var(--text-muted)' }}>Start the pipeline first to generate data data.</p>
      </div>
    );
  }

  if (!summary || !trends) return <div>Loading Analytics...</div>;

  return (
    <div>
      <h1 style={{ fontSize: '32px', marginBottom: '30px' }}>Weekly Analytics & Trends</h1>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '20px', marginBottom: '40px' }}>
        <div className="glass-panel">
          <h3 style={{ color: 'var(--text-muted)' }}>Total Records</h3>
          <p style={{ fontSize: '36px', fontWeight: 'bold' }}>{summary.total_predictions.toLocaleString()}</p>
        </div>
        <div className="glass-panel">
          <h3 style={{ color: 'var(--text-muted)' }}>Average Confidence</h3>
          <p style={{ fontSize: '36px', fontWeight: 'bold' }}>{(summary.avg_confidence * 100).toFixed(1)}%</p>
        </div>
        <div className="glass-panel">
          <h3 style={{ color: 'var(--text-muted)' }}>Dominant State</h3>
          <p style={{ fontSize: '36px', fontWeight: 'bold', color: 'var(--state-focused)' }}>
            {Object.keys(summary.state_distribution).reduce((a, b) => summary.state_distribution[a] > summary.state_distribution[b] ? a : b, 'None')}
          </p>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: '30px' }}>
        <div className="glass-panel" style={{ height: '400px' }}>
          <h2 style={{ marginBottom: '20px' }}>Trend Analysis</h2>
          {trends.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={trends} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                <defs>
                  <linearGradient id="colorFocused" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="var(--state-focused)" stopOpacity={0.8}/>
                    <stop offset="95%" stopColor="var(--state-focused)" stopOpacity={0}/>
                  </linearGradient>
                  <linearGradient id="colorFatigued" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="var(--state-fatigued)" stopOpacity={0.8}/>
                    <stop offset="95%" stopColor="var(--state-fatigued)" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <XAxis dataKey="date" stroke="var(--text-muted)" />
                <YAxis stroke="var(--text-muted)" />
                <CartesianGrid strokeDasharray="3 3" stroke="var(--glass-border)" />
                <Tooltip contentStyle={{ backgroundColor: '#18191c', border: '1px solid var(--glass-border)' }} />
                <Legend />
                <Area type="monotone" dataKey="Focused" stroke="var(--state-focused)" fillOpacity={1} fill="url(#colorFocused)" />
                <Area type="monotone" dataKey="Fatigued" stroke="var(--state-fatigued)" fillOpacity={1} fill="url(#colorFatigued)" />
                <Area type="monotone" dataKey="Overloaded" stroke="var(--state-overloaded)" fillOpacity={0} />
                <Area type="monotone" dataKey="Normal" stroke="var(--state-normal)" fillOpacity={0} />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div style={{ display: 'flex', height: '100%', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)' }}>
              No trend data available yet.
            </div>
          )}
        </div>

        <div className="glass-panel">
          <h2 style={{ marginBottom: '20px' }}>Generated Insights</h2>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '15px' }}>
            {insights && insights.insights.map((ins, idx) => (
              <div key={idx} style={{ padding: '15px', background: 'var(--glass-bg)', borderRadius: '12px', borderLeft: '4px solid var(--state-normal)' }}>
                {ins}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
