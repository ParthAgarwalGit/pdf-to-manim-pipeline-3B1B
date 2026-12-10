import { requireWorker } from '@/lib/auth';
import { handle, json } from '@/lib/http';
import { runningJobs } from '@/lib/jobs';
import { bad } from '@/lib/validate';

/** GET /api/worker/jobs?status=running — for restart recovery. */
export async function GET(req: Request) {
  return handle(async () => {
    const backend = requireWorker(req);
    if (new URL(req.url).searchParams.get('status') !== 'running') throw bad('Only status=running is supported.');
    return json({ jobs: await runningJobs(backend) });
  });
}
