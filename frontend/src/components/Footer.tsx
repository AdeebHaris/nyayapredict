import React from 'react';

export default function Footer(): React.JSX.Element {
  return (
    <footer style={{ 
      borderTop: '1px solid var(--border-subtle)', 
      padding: '24px 32px', 
      background: 'rgba(6, 8, 14, 0.95)', 
      marginTop: '48px'
    }}>
      <div style={{ maxWidth: '1400px', margin: '0 auto', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px', fontSize: '12.5px', color: 'var(--text-muted)' }}>
        <div>
          Nyaya<strong style={{ color: 'var(--accent-gold)' }}>Predict</strong> &copy; 2026 — Indian Judicial Intelligence & Case Decision Support
        </div>
        <div>
          Trained on 220,527 Authentic Cases • Section 89 CPC Compromise Engine
        </div>
      </div>
    </footer>
  );
}
