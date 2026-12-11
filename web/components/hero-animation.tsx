import type { CSSProperties } from 'react';

// Manim's Create, in SVG + CSS: the axes draw in, the curve is traced with stroke-dashoffset,
// a dot rides along it, then the formula fades in. Every path uses pathLength="1" so the dash
// maths in globals.css (.m-draw, .m-dot, .m-fade) is in fractions of the path. With
// prefers-reduced-motion the final frame shows at once.

const OX = 64; // origin, in viewBox units
const OY = 160;
const UX = 38; // one unit along x
const UY = 78; // one unit along y

const px = (x: number) => +(OX + UX * x).toFixed(1);
const py = (y: number) => +(OY - UY * y).toFixed(1);

function sinePath(from: number, to: number, step: number): string {
  const parts: string[] = [];
  for (let x = from; x <= to + 1e-9; x += step) parts.push(`${parts.length ? 'L' : 'M'}${px(x)} ${py(Math.sin(x))}`);
  return parts.join('');
}

const CURVE = sinePath(-0.6, 10, 0.05);
const X_TICKS = [1, 2, 3, 4, 5, 6].map((k) => px((k * Math.PI) / 2));
const X_LABELS = [
  { x: px(Math.PI), text: 'π' },
  { x: px(2 * Math.PI), text: '2π' },
  { x: px(3 * Math.PI), text: '3π' },
];

const timing = (delay: number, dur: number) => ({ '--delay': `${delay}s`, '--dur': `${dur}s` }) as CSSProperties;

export function HeroAnimation() {
  return (
    <svg viewBox="0 0 480 300" role="img" aria-labelledby="hero-anim-title" className="h-auto w-full">
      <title id="hero-anim-title">A sine curve drawn on a pair of axes, with a dot travelling along it and the label f(x) = sin x</title>

      <g fill="none" stroke="var(--muted)" strokeWidth="1.5" strokeLinecap="round">
        <path className="m-draw" style={timing(0.1, 0.9)} pathLength={1} d={`M24 ${OY}H452`} />
        <path className="m-draw" style={timing(0.25, 0.9)} pathLength={1} d={`M${OX} 276V40`} />
      </g>
      <g className="m-fade" style={timing(0.9, 0.3)} fill="var(--muted)">
        <path d={`M464 ${OY}L452 ${OY - 5.5}V${OY + 5.5}Z`} />
        <path d={`M${OX} 28L${OX - 5.5} 40H${OX + 5.5}Z`} />
      </g>

      <g className="m-fade" style={timing(1.0, 0.5)}>
        <g stroke="var(--muted)" strokeWidth="1.25">
          {X_TICKS.map((x) => (
            <path key={x} d={`M${x} ${OY - 5}V${OY + 5}`} />
          ))}
          <path d={`M${OX - 5} ${py(1)}H${OX + 5}M${OX - 5} ${py(-1)}H${OX + 5}`} />
        </g>
        <g fill="var(--muted)" fontFamily="var(--font-mono)" fontSize="12">
          {X_LABELS.map((l) => (
            <text key={l.text} x={l.x} y={OY + 34} textAnchor="middle">
              {l.text}
            </text>
          ))}
          <text x={OX - 10} y={py(1) + 4} textAnchor="end">
            1
          </text>
          <text x={OX - 10} y={py(-1) + 4} textAnchor="end">
            −1
          </text>
        </g>
      </g>

      <path
        className="m-draw"
        style={timing(1.3, 1.8)}
        pathLength={1}
        d={CURVE}
        fill="none"
        stroke="var(--blue)"
        strokeOpacity="0.18"
        strokeWidth="9"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        className="m-draw"
        style={timing(1.3, 1.8)}
        pathLength={1}
        d={CURVE}
        fill="none"
        stroke="var(--blue)"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      <path
        className="m-dot"
        style={timing(3.2, 2.2)}
        pathLength={1}
        d={CURVE}
        fill="none"
        stroke="var(--yellow)"
        strokeOpacity="0.25"
        strokeWidth="22"
        strokeLinecap="round"
      />
      <path
        className="m-dot"
        style={timing(3.2, 2.2)}
        pathLength={1}
        d={CURVE}
        fill="none"
        stroke="var(--yellow)"
        strokeWidth="11"
        strokeLinecap="round"
      />

      <text
        className="m-fade"
        style={timing(5.2, 0.7)}
        x="268"
        y="54"
        fontFamily="var(--font-mono)"
        fontSize="17"
        fill="var(--text)"
      >
        f(x) = <tspan fill="var(--blue)">sin x</tspan>
      </text>
    </svg>
  );
}
