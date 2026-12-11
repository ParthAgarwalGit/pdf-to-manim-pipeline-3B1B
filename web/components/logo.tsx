import Link from 'next/link';

/** One sine period inside a rounded square. Same drawing as app/icon.svg. */
export function LogoMark({ className = 'size-7' }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true" className={className}>
      <rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="#12141a" stroke="#58C4DD" strokeOpacity="0.5" strokeWidth="1.5" />
      <path
        d="M6.5 16C9.6 6.6 13 6.6 16 16S22.4 25.4 25.5 16"
        fill="none"
        stroke="#58C4DD"
        strokeWidth="2.25"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function LogoLink() {
  return (
    <Link href="/" className="flex items-center gap-2.5 rounded-md text-[15px] font-semibold tracking-tight text-fg">
      <LogoMark />
      <span>
        pdf2manim <span className="text-muted">Studio</span>
      </span>
    </Link>
  );
}
