import { KeyRound } from 'lucide-react';
import type { Metadata } from 'next';
import Link from 'next/link';
import { redirect } from 'next/navigation';
import { AccessForm } from '@/components/access-form';
import { SiteHeader } from '@/components/site-header';
import { getSession } from '@/lib/auth';
import { safeNextPath } from '@/lib/client/access';

export const metadata: Metadata = {
  title: 'Access',
};

export default async function AccessPage({ searchParams }: PageProps<'/access'>) {
  const next = safeNextPath((await searchParams).next);
  if (await getSession()) redirect(next); // already signed in

  return (
    <>
      <SiteHeader />
      <main className="flex flex-1 items-center justify-center px-5 py-16">
        <div className="w-full max-w-sm rounded-2xl border border-border bg-surface p-6 shadow-2xl shadow-black/40 sm:p-8">
          <span className="grid size-10 place-items-center rounded-xl border border-border bg-surface-2 text-blue">
            <KeyRound aria-hidden="true" className="size-5" />
          </span>
          <h1 className="mt-5 text-xl font-semibold tracking-tight">Enter the access code</h1>
          <p className="mt-2 text-sm leading-relaxed text-muted">
            The studio is invite-only. Enter the code you were given to start making videos.
          </p>
          <AccessForm next={next} />
          <p className="mt-6 text-center text-sm text-muted">
            <Link href="/" className="rounded-sm hover:text-fg">
              Back to the home page
            </Link>
          </p>
        </div>
      </main>
    </>
  );
}
