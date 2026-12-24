export default function SumSaarLogo() {
  return (
    <span className="d-inline-flex flex-column align-items-start lh-1">
      <img
        src="/logo-full.png"
        alt="SumSaar"
        style={{
          height: '34px',
          width: 'auto',
          objectFit: 'contain',
          display: 'block',
        }}
      />
      <span
        className="d-none d-sm-block"
        style={{
          fontSize: '0.52rem',
          letterSpacing: '0.14em',
          color: 'var(--text-muted-color)',
          marginTop: '3px',
        }}
      >
        KNOWLEDGE • AGGREGATE • SUMMARIZE
      </span>
    </span>
  );
}
