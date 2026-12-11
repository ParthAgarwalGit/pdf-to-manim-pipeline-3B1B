import { requireWorker } from '@/lib/auth';
import { handle, json } from '@/lib/http';
import { releaseInput, requireJobId } from '@/lib/jobs';

/** Delete jobs/<id>/input.pdf once the worker has it (deletes are free on Blob). */
export async function POST(req: Request, ctx: { params: Promise<{ id: string }> }) {
  return handle(async () => {
    const backend = requireWorker(req);
    const id = requireJobId((await ctx.params).id);
    await releaseInput(backend, id);
    return json({ ok: true });
  });
}
