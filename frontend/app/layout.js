import './globals.css';
import Link from 'next/link';

export const metadata = {
  title: 'NeuroPulse: Advanced Cognitive Monitor',
  description: 'Real-time classification and weekly trends of cognitive states.',
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        <nav style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '20px 40px',
          borderBottom: '1px solid var(--glass-border)',
          background: 'rgba(0,0,0,0.2)',
          backdropFilter: 'blur(10px)',
          position: 'sticky',
          top: 0,
          zIndex: 100
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <span style={{ fontSize: '28px' }}>🧠</span>
            <h1 style={{ fontSize: '24px', letterSpacing: '-0.5px' }}>NeuroPulse</h1>
          </div>
          <div style={{ display: 'flex', gap: '20px' }}>
            <Link href="/" className="glass-btn">Live Monitor</Link>
            <Link href="/analytics" className="glass-btn">Weekly Trends</Link>
          </div>
        </nav>
        <main style={{ padding: '40px', maxWidth: '1200px', margin: '0 auto' }}>
          {children}
        </main>
      </body>
    </html>
  );
}
