import { requireUser } from '@/lib/auth';
import { handle, json } from '@/lib/http';
import { cancelJob, requireJobId } from '@/lib/jobs';

/** queued/uploading → cancelled; running → cancelRequested (the worker stops it). */
export async function POST(req: Request, ctx: { params: Promise<{ id: string }> }) {
  return handle(async () => {
    const backend = requireUser(req);
    const id = requireJobId((await ctx.params).id);
    return json({ job: await cancelJob(backend, id) });
  });
}
