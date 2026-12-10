import { requireUser } from '@/lib/auth';
import { baseUrl, handle, json, readJsonObject } from '@/lib/http';
import { createJob, listJobs } from '@/lib/jobs';

/** Create a job and get a presigned PUT URL for its PDF. */
export async function POST(req: Request) {
  return handle(async () => {
    const backend = requireUser(req);
    const body = await readJsonObject(req);
    return json(await createJob(backend, body, baseUrl(req)), 201);
  });
}

/** GET /api/jobs?ids=a,b — at most 50; unknown ids are skipped. */
export async function GET(req: Request) {
  return handle(async () => {
    const backend = requireUser(req);
    const ids = new URL(req.url).searchParams.get('ids');
    return json({ jobs: await listJobs(backend, ids) });
  });
}
