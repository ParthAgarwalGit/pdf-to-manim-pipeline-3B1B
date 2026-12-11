import { ArrowRight } from 'lucide-react';
import type { Metadata } from 'next';
import { ButtonLink } from '@/components/button';
import { SiteFooter } from '@/components/site-footer';
import { CONTAINER, SiteHeader } from '@/components/site-header';

export const metadata: Metadata = {
  title: 'Not found',
};

export default function NotFound() {
  return (
    <>
      <SiteHeader />
      <main className={`${CONTAINER} flex flex-1 flex-col items-center justify-center py-20 text-center`}>
        <p className="font-mono text-sm text-blue tabular-nums">404</p>
        <h1 className="mt-3 text-3xl font-semibold tracking-tight">Nothing here</h1>
        <p className="mt-3 max-w-md text-pretty text-muted">
          This page doesn&apos;t exist, or the link to a video is wrong. Videos you made in this browser are listed in
          the studio.
        </p>
        <div className="mt-8 flex flex-wrap justify-center gap-3">
          <ButtonLink href="/studio" prefetch={false}>
            Open the studio
            <ArrowRight aria-hidden="true" />
          </ButtonLink>
          <ButtonLink href="/" variant="secondary">
            Home
          </ButtonLink>
        </div>
      </main>
      <SiteFooter />
    </>
  );
}
