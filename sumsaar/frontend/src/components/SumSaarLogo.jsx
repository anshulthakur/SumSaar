export default function SumSaarLogo() {
  return (
    <span className="d-inline-flex align-items-center gap-2">
      <svg
        width="36"
        height="36"
        viewBox="0 0 64 64"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
      >
        <defs>
          <linearGradient id="navSumSaarGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#0d9488" />
            <stop offset="50%" stopColor="#0284c7" />
            <stop offset="100%" stopColor="#4f46e5" />
          </linearGradient>
        </defs>
        <ellipse
          cx="32"
          cy="32"
          rx="29"
          ry="10"
          transform="rotate(-24 32 32)"
          fill="none"
          stroke="url(#navSumSaarGrad)"
          strokeWidth="2.8"
          strokeOpacity="0.6"
        />
        <circle cx="32" cy="32" r="21" fill="none" stroke="url(#navSumSaarGrad)" strokeWidth="4.6" />
        <path
          d="M40 21.5 H24.5 L34.5 32 L24.5 42.5 H40"
          fill="none"
          stroke="url(#navSumSaarGrad)"
          strokeWidth="4.6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
      <span className="d-flex flex-column lh-1">
        <span className="fw-bold" style={{ fontSize: '1.2rem', letterSpacing: '-0.02em' }}>
          <span style={{ color: 'var(--text-color)' }}>Sum</span>
          <span
            style={{
              background: 'linear-gradient(135deg, #0d9488 0%, #0284c7 50%, #4f46e5 100%)',
              WebkitBackgroundClip: 'text',
              WebkitTextFillColor: 'transparent',
            }}
          >
            Saar
          </span>
        </span>
        <span
          className="d-none d-sm-block"
          style={{
            fontSize: '0.54rem',
            letterSpacing: '0.14em',
            color: 'var(--text-muted-color)',
            marginTop: '2px',
          }}
        >
          KNOWLEDGE • AGGREGATE • SUMMARIZE
        </span>
      </span>
    </span>
  );
}
