import { requireWorker } from '@/lib/auth';
import { handle, json, readJsonObject } from '@/lib/http';
import { failJob, requireJobId } from '@/lib/jobs';

/** → 'cancelled' if the user asked to cancel, else 'failed'. */
export async function POST(req: Request, ctx: { params: Promise<{ id: string }> }) {
  return handle(async () => {
    const backend = requireWorker(req);
    const id = requireJobId((await ctx.params).id);
    const body = await readJsonObject(req);
    return json({ job: await failJob(backend, id, body) });
  });
}
