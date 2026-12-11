import { requireWorker } from '@/lib/auth';
import { baseUrl, handle, json, readJsonObject } from '@/lib/http';
import { requireJobId, workerUploadUrl } from '@/lib/jobs';

/** Presigned PUT (1 h) for the web video (≤ 600 MB) or the poster (≤ 5 MB). */
export async function POST(req: Request, ctx: { params: Promise<{ id: string }> }) {
  return handle(async () => {
    const backend = requireWorker(req);
    const id = requireJobId((await ctx.params).id);
    const body = await readJsonObject(req);
    return json(await workerUploadUrl(backend, id, body, baseUrl(req)));
  });
}
