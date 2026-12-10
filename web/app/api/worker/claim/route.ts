import { requireWorker } from '@/lib/auth';
import { baseUrl, handle, json, readJsonObject } from '@/lib/http';
import { claimJob } from '@/lib/jobs';
import { bad, parseWorkerReport } from '@/lib/validate';

/** Heartbeat + atomically take the oldest queued job that fits maxBudgetUsd. */
export async function POST(req: Request) {
  return handle(async () => {
    const backend = requireWorker(req);
    const body = await readJsonObject(req);
    const worker = parseWorkerReport(body.worker);
    const max = body.maxBudgetUsd;
    if (typeof max !== 'number' || !Number.isFinite(max)) throw bad('maxBudgetUsd must be a number.');
    return json(await claimJob(backend, worker, max, baseUrl(req)));
  });
}
