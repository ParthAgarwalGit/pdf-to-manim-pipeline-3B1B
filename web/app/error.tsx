'use client'; // error boundaries are client components

import { RotateCcw } from 'lucide-react';
import { useEffect } from 'react';
import { Button, ButtonLink } from '@/components/button';
import { SiteFooter } from '@/components/site-footer';
import { CONTAINER, SiteHeader } from '@/components/site-header';

// Next 16 passes `retry` (re-fetch and re-render the segment); `error` may be any thrown value.
export default function ErrorPage({ error, retry }: { error: unknown; retry: () => void }) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  const digest = error instanceof Error && 'digest' in error && typeof error.digest === 'string' ? error.digest : null;

  return (
    <>
      <title>Something went wrong · pdf2manim Studio</title>
      <SiteHeader />
      <main className={`${CONTAINER} flex flex-1 flex-col items-center justify-center py-20 text-center`}>
        <p className="font-mono text-sm text-red">Error</p>
        <h1 className="mt-3 text-3xl font-semibold tracking-tight">Something went wrong</h1>
        <p className="mt-3 max-w-md text-pretty text-muted">
          The studio couldn&apos;t load this page. It may be a passing problem, so try again in a moment.
        </p>
        {digest ? <p className="mt-3 font-mono text-xs text-muted">Reference: {digest}</p> : null}
        <div className="mt-8 flex flex-wrap justify-center gap-3">
          <Button onClick={() => retry()}>
            <RotateCcw aria-hidden="true" />
            Try again
          </Button>
          <ButtonLink href="/" variant="secondary">
            Home
          </ButtonLink>
        </div>
      </main>
      <SiteFooter />
    </>
  );
}
