import type { ReactNode } from 'react';
import { LogoLink } from './logo';

export const CONTAINER = 'mx-auto w-full max-w-[1120px] px-5 sm:px-8';

/** The top bar: the logo on the left, page-specific links and actions on the right. */
export function SiteHeader({ children }: { children?: ReactNode }) {
  return (
    <header className="relative z-10">
      <div className={`${CONTAINER} flex h-16 items-center justify-between gap-4`}>
        <LogoLink />
        {children ? <div className="flex items-center gap-1 sm:gap-2">{children}</div> : null}
      </div>
    </header>
  );
}
