import { requireUser } from '@/lib/auth';
import { baseUrl, handle, json } from '@/lib/http';
import { getJobView, requireJobId } from '@/lib/jobs';

export async function GET(req: Request, ctx: { params: Promise<{ id: string }> }) {
  return handle(async () => {
    const backend = requireUser(req);
    const id = requireJobId((await ctx.params).id);
    return json(await getJobView(backend, id, baseUrl(req)));
  });
}
