import { requireWorker } from '@/lib/auth';
import { baseUrl, handle, json } from '@/lib/http';
import { requireJobId, workerJobView } from '@/lib/jobs';

/** `{job, pdfUrl}`; pdfUrl only while the input PDF still exists. */
export async function GET(req: Request, ctx: { params: Promise<{ id: string }> }) {
  return handle(async () => {
    const backend = requireWorker(req);
    const id = requireJobId((await ctx.params).id);
    return json(await workerJobView(backend, id, baseUrl(req)));
  });
}
