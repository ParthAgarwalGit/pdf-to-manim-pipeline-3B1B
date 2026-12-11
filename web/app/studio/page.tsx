import type { Metadata } from 'next';
import { SignOutButton } from '@/components/sign-out-button';
import { SiteFooter } from '@/components/site-footer';
import { CONTAINER, SiteHeader } from '@/components/site-header';
import { StudioDashboard } from '@/components/studio-dashboard';
import { requireSession } from '@/lib/auth';
import { tryBackend } from '@/lib/backend';
import type { StudioStatus } from '@/lib/client/api';
import { studioStatus } from '@/lib/jobs';

export const metadata: Metadata = {
  title: 'Studio',
};

/** The first status for the cards, so they don't start on "Loading…"; the client polls from there. */
async function initialStatus(): Promise<StudioStatus | null> {
  const backend = tryBackend();
  if (!backend) return null;
  try {
    return await studioStatus(backend);
  } catch (err) {
    console.error('[studio] status for the first render failed', err);
    return null;
  }
}

export default async function StudioPage() {
  await requireSession('/studio');
  const status = await initialStatus();

  return (
    <>
      <div className="relative overflow-hidden">
        <div aria-hidden="true" className="grid-backdrop" />
        <SiteHeader>
          <SignOutButton />
        </SiteHeader>
        <div className={`${CONTAINER} relative pt-6 pb-8 sm:pt-10`}>
          <p className="font-mono text-xs tracking-[0.2em] text-blue uppercase">Studio</p>
          <h1 className="mt-3 text-3xl font-semibold tracking-tight text-balance sm:text-4xl">Make a video from a PDF</h1>
          <p className="mt-3 max-w-2xl text-pretty text-muted">
            Videos render one at a time on the studio&apos;s own PC: a concept video takes about an hour, a lecture often
            runs overnight. You can close this tab; your videos stay listed in this browser.
          </p>
        </div>
      </div>
      <main className={`${CONTAINER} pb-16`}>
        <StudioDashboard initialStatus={status} />
      </main>
      <SiteFooter />
    </>
  );
}
