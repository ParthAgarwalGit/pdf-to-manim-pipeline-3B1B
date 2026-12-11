import { ArrowUpRight } from 'lucide-react';
import { LogoMark } from './logo';
import { CONTAINER } from './site-header';

export const REPO_URL = 'https://github.com/ParthAgarwalGit/pdf-to-manim-pipeline-3B1B';

export function SiteFooter() {
  return (
    <footer className="mt-auto border-t border-border/60">
      <div className={`${CONTAINER} flex flex-col gap-3 py-8 text-sm text-muted sm:flex-row sm:items-center sm:justify-between`}>
        <div className="flex items-center gap-2.5">
          <LogoMark className="size-5" />
          <span>Built with Manim, Gemini and Blender</span>
        </div>
        <a href={REPO_URL} className="inline-flex items-center gap-1 rounded-md hover:text-fg">
          Open source on GitHub
          <ArrowUpRight aria-hidden="true" className="size-4" />
        </a>
      </div>
    </footer>
  );
}
