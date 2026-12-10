import { requireWorker } from '@/lib/auth';
import { handle, json, readJsonObject } from '@/lib/http';
import { completeJob, requireJobId } from '@/lib/jobs';

/** Mark done (409 when the video blob is missing). */
export async function POST(req: Request, ctx: { params: Promise<{ id: string }> }) {
  return handle(async () => {
    const backend = requireWorker(req);
    const id = requireJobId((await ctx.params).id);
    const body = await readJsonObject(req);
    return json({ job: await completeJob(backend, id, body) });
  });
}
