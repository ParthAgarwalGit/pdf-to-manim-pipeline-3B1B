import { ArrowLeft } from 'lucide-react';
import type { Metadata } from 'next';
import { headers } from 'next/headers';
import { notFound } from 'next/navigation';
import { cache } from 'react';
import { ButtonLink } from '@/components/button';
import { JobView } from '@/components/job-view';
import { SignOutButton } from '@/components/sign-out-button';
import { SiteFooter } from '@/components/site-footer';
import { CONTAINER, SiteHeader } from '@/components/site-header';
import { getSession, requireSession } from '@/lib/auth';
import { getBackend } from '@/lib/backend';
import { HttpError } from '@/lib/http';
import { isJobId } from '@/lib/ids';
import { getJobView } from '@/lib/jobs';
import { limits } from '@/lib/options';

/** The origin for the fs driver's signed media links, as the API routes work it out. */
async function siteOrigin(): Promise<string> {
  const env = process.env.PUBLIC_URL?.trim();
  if (env) return env.replace(/\/+$/, '');
  const h = await headers();
  const host = h.get('x-forwarded-host') ?? h.get('host') ?? 'localhost:3000';
  const proto = h.get('x-forwarded-proto')?.split(',')[0]?.trim() || 'http';
  return `${proto}://${host}`;
}

/** The job as GET /api/jobs/:id returns it, or null when there is no such job. Once per request. */
const loadView = cache(async (id: string) => {
  if (!isJobId(id)) return null;
  try {
    return await getJobView(getBackend(), id, await siteOrigin());
  } catch (err) {
    if (err instanceof HttpError && err.status === 404) return null;
    throw err;
  }
});

export async function generateMetadata({ params }: PageProps<'/jobs/[id]'>): Promise<Metadata> {
  if (!(await getSession())) return { title: 'Video' };
  const view = await loadView((await params).id);
  return { title: view ? view.job.title : 'Not found' };
}

export default async function JobPage({ params }: PageProps<'/jobs/[id]'>) {
  const { id } = await params;
  await requireSession(`/jobs/${id}`);
  const view = await loadView(id);
  if (!view) notFound();

  return (
    <>
      <SiteHeader>
        <ButtonLink href="/studio" variant="ghost" size="sm">
          <ArrowLeft aria-hidden="true" />
          Studio
        </ButtonLink>
        <SignOutButton />
      </SiteHeader>
      <main className={`${CONTAINER} pt-6 pb-16 sm:pt-10`}>
        <JobView key={id} initial={view} retentionDays={limits().retentionDays} />
      </main>
      <SiteFooter />
    </>
  );
}
