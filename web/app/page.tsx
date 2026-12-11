import {
  ArrowRight,
  AudioLines,
  BookOpenText,
  Box,
  Clapperboard,
  type LucideIcon,
  Mic,
  Presentation,
  Scale,
  ScanEye,
  Target,
  GraduationCap,
} from 'lucide-react';
import { buttonClass, ButtonLink } from '@/components/button';
import { HeroAnimation } from '@/components/hero-animation';
import { SiteFooter } from '@/components/site-footer';
import { CONTAINER, SiteHeader } from '@/components/site-header';

const STEPS: { title: string; icon: LucideIcon }[] = [
  { title: 'Reads every page', icon: BookOpenText },
  { title: 'Plans one lesson around a central question', icon: Target },
  { title: 'Writes and voices the narration', icon: Mic },
  { title: 'Animates each scene and checks every frame for overlaps and cut-off text', icon: ScanEye },
  { title: 'Renders, joins and delivers your video', icon: Clapperboard },
];

const OPTIONS: { title: string; body: string; icon: LucideIcon; tone: string }[] = [
  {
    title: 'On-camera presenter',
    body: 'A fictional lecturer introduces chapters.',
    icon: Presentation,
    tone: 'text-teal',
  },
  {
    title: '3D object shots',
    body: 'Blender renders for physical craft such as drones; other topics stay 2D.',
    icon: Box,
    tone: 'text-gold',
  },
  {
    title: 'Two narrator voices',
    body: 'A female voice (Sulafat) or a male voice (Charon).',
    icon: AudioLines,
    tone: 'text-green',
  },
  {
    title: 'Audience level',
    body: 'Pitched for high school, undergraduate or graduate viewers.',
    icon: GraduationCap,
    tone: 'text-purple',
  },
];

function SectionHeading({ id, eyebrow, title }: { id: string; eyebrow: string; title: string }) {
  return (
    <div>
      <p className="font-mono text-xs tracking-[0.2em] text-blue uppercase">{eyebrow}</p>
      <h2 id={id} className="mt-3 text-2xl font-semibold tracking-tight text-balance sm:text-3xl">
        {title}
      </h2>
    </div>
  );
}

/** A tiny plot: more periods for the longer mode. */
function ModeGlyph({ periods }: { periods: number }) {
  const w = 120;
  const h = 32;
  const pts: string[] = [];
  for (let i = 0; i <= 96; i++) {
    const x = (i / 96) * w;
    const y = h / 2 - (h / 2 - 3) * Math.sin((i / 96) * periods * 2 * Math.PI);
    pts.push(`${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`);
  }
  return (
    <svg viewBox={`0 0 ${w} ${h}`} aria-hidden="true" className="h-8 w-[120px]">
      <path d={`M0 ${h / 2}H${w}`} stroke="var(--border-strong)" strokeWidth="1" />
      <path d={pts.join('')} fill="none" stroke="var(--blue)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function ModeCard({
  tag,
  name,
  description,
  facts,
  periods,
}: {
  tag: string;
  name: string;
  description: string;
  facts: [string, string][];
  periods: number;
}) {
  return (
    <article className="flex flex-col rounded-2xl border border-border bg-surface p-6 sm:p-7">
      <div className="flex items-start justify-between gap-4">
        <span className="rounded-md border border-border bg-surface-2 px-2 py-0.5 font-mono text-xs text-muted">{tag}</span>
        <ModeGlyph periods={periods} />
      </div>
      <h3 className="mt-5 text-xl font-semibold tracking-tight">{name}</h3>
      <p className="mt-2 text-muted">{description}</p>
      <dl className="mt-6 grid gap-px overflow-hidden rounded-xl border border-border bg-border sm:grid-cols-2">
        {facts.map(([label, value]) => (
          <div key={label} className="bg-surface-2 px-4 py-3">
            <dt className="font-mono text-[11px] tracking-[0.14em] text-muted uppercase">{label}</dt>
            <dd className="mt-1 text-sm font-medium text-fg tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
    </article>
  );
}

export default function Home() {
  return (
    <>
      <div className="relative overflow-hidden">
        <div aria-hidden="true" className="grid-backdrop" />
        <SiteHeader>
          <nav aria-label="Sections" className="hidden items-center sm:flex">
            <a href="#how" className="rounded-md px-3 py-2 text-sm text-muted hover:text-fg">
              How it works
            </a>
            <a href="#modes" className="rounded-md px-3 py-2 text-sm text-muted hover:text-fg">
              Modes
            </a>
          </nav>
          <ButtonLink href="/studio" prefetch={false} size="sm">
            Open the studio
          </ButtonLink>
        </SiteHeader>

        <section
          aria-labelledby="hero-title"
          className={`${CONTAINER} relative grid items-center gap-12 pt-10 pb-20 sm:pt-16 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)] lg:gap-14 lg:pt-20 lg:pb-28`}
        >
          <div>
            <p className="font-mono text-xs tracking-[0.2em] text-blue uppercase">PDF → narrated Manim video</p>
            <h1
              id="hero-title"
              className="mt-4 text-4xl leading-[1.08] font-semibold tracking-tight text-balance sm:text-5xl lg:text-[3.35rem]"
            >
              Turn lecture PDFs into animated video lessons
            </h1>
            <p className="mt-5 max-w-xl text-lg leading-relaxed text-pretty text-muted">
              Upload notes, slides or a paper. The studio reads every page, writes a narrated lesson and animates it
              scene by scene in Manim.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <ButtonLink href="/studio" prefetch={false} size="lg">
                Open the studio
                <ArrowRight aria-hidden="true" />
              </ButtonLink>
              <a href="#how" className={buttonClass('secondary', 'lg')}>
                See how it works
              </a>
            </div>
          </div>
          <figure className="rounded-2xl border border-border bg-surface/80 p-3 shadow-2xl shadow-black/50 sm:p-5">
            <div className="flex items-center justify-between px-1 pb-2 font-mono text-[11px] text-muted">
              <span>scene_01 · Create</span>
              <span className="tabular-nums">16:9</span>
            </div>
            <div className="rounded-xl bg-bg">
              <HeroAnimation />
            </div>
          </figure>
        </section>
      </div>

      <main>
        <section id="modes" aria-labelledby="modes-title" className={`${CONTAINER} py-16 sm:py-20`}>
          <SectionHeading id="modes-title" eyebrow="Modes" title="Two ways to teach a document" />
          <div className="mt-10 grid gap-5 md:grid-cols-2">
            <ModeCard
              tag="brief"
              name="Concept visualizer"
              description="A focused 3–8 minute video on the main ideas."
              facts={[
                ['Render time', 'Typically about an hour'],
                ['Model usage', 'Up to $4'],
              ]}
              periods={1}
            />
            <ModeCard
              tag="deep"
              name="In-depth lecture"
              description="A 15–25 minute lecture that walks through the whole document."
              facts={[
                ['Render time', 'Several hours, often overnight'],
                ['Model usage', 'Up to $30'],
              ]}
              periods={3}
            />
          </div>
        </section>

        <section id="how" aria-labelledby="how-title" className="border-y border-border/60 bg-surface/40">
          <div className={`${CONTAINER} py-16 sm:py-20`}>
            <SectionHeading id="how-title" eyebrow="How it works" title="From pages to a finished lesson" />
            <ol className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
              {STEPS.map((step, i) => (
                <li key={step.title} className="flex flex-col rounded-2xl border border-border bg-surface p-5">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-sm text-blue tabular-nums">{String(i + 1).padStart(2, '0')}</span>
                    <step.icon aria-hidden="true" className="size-5 text-muted" />
                  </div>
                  <p className="mt-4 leading-snug font-medium text-fg">{step.title}</p>
                </li>
              ))}
            </ol>
          </div>
        </section>

        <section aria-labelledby="options-title" className={`${CONTAINER} py-16 sm:py-20`}>
          <SectionHeading id="options-title" eyebrow="Options" title="Shape the video to the material" />
          <div className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {OPTIONS.map((o) => (
              <div key={o.title} className="rounded-2xl border border-border bg-surface p-5">
                <o.icon aria-hidden="true" className={`size-5 ${o.tone}`} />
                <h3 className="mt-4 font-medium text-fg">{o.title}</h3>
                <p className="mt-1.5 text-sm leading-relaxed text-muted">{o.body}</p>
              </div>
            ))}
          </div>
        </section>

        <section aria-labelledby="fair-title" className={`${CONTAINER} pb-20`}>
          <div className="flex flex-col gap-4 rounded-2xl border border-gold/30 bg-gold/5 p-5 sm:flex-row sm:items-start sm:p-6">
            <Scale aria-hidden="true" className="size-5 shrink-0 text-gold" />
            <div>
              <h2 id="fair-title" className="font-mono text-xs tracking-[0.18em] text-gold uppercase">
                Fair use
              </h2>
              <p className="mt-2 leading-relaxed text-fg/90">
                Access is by invite code. Each video is capped at $30 and the studio at $60 a day; when today&apos;s
                budget is used up, new videos wait until the next day (IST). PDFs are deleted once rendered; videos are
                kept for 14 days.
              </p>
            </div>
          </div>
        </section>
      </main>

      <SiteFooter />
    </>
  );
}
