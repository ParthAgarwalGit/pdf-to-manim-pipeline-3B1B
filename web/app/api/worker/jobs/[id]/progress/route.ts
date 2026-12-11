import { requireWorker } from '@/lib/auth';
import { handle, json, readJsonObject } from '@/lib/http';
import { reportProgress, requireJobId } from '@/lib/jobs';

/** Phase/scenes/cost update; answers whether the user asked to cancel. */
export async function POST(req: Request, ctx: { params: Promise<{ id: string }> }) {
  return handle(async () => {
    const backend = requireWorker(req);
    const id = requireJobId((await ctx.params).id);
    const body = await readJsonObject(req);
    return json(await reportProgress(backend, id, body));
  });
}
