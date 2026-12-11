import { requireWorker } from '@/lib/auth';
import { handle, json, readJsonObject } from '@/lib/http';
import { storeHeartbeat } from '@/lib/jobs';
import { parseWorkerReport } from '@/lib/validate';

export async function POST(req: Request) {
  return handle(async () => {
    const backend = requireWorker(req);
    const body = await readJsonObject(req);
    await storeHeartbeat(backend, parseWorkerReport(body.worker));
    return json({ ok: true });
  });
}
