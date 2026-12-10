import { requireUser } from '@/lib/auth';
import { handle, json } from '@/lib/http';
import { studioStatus } from '@/lib/jobs';

export async function GET(req: Request) {
  return handle(async () => json(await studioStatus(requireUser(req))));
}
