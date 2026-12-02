import type {SVGProps} from "react";

type IconProps = SVGProps<SVGSVGElement>;

const common = {
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.75,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
};

export function MenuIcon(props: IconProps) {
  return (
    <svg {...common} {...props}>
      <path d="M4 6.5h16M4 12h16M4 17.5h16" />
    </svg>
  );
}

export function CloseIcon(props: IconProps) {
  return (
    <svg {...common} {...props}>
      <path d="m6 6 12 12M18 6 6 18" />
    </svg>
  );
}

export function SearchIcon(props: IconProps) {
  return (
    <svg {...common} {...props}>
      <circle cx="10.75" cy="10.75" r="6.25" />
      <path d="m15.5 15.5 4 4" />
    </svg>
  );
}

export function ShieldIcon(props: IconProps) {
  return (
    <svg {...common} {...props}>
      <path d="M12 3.25 19 6v5.2c0 4.3-2.8 7.75-7 9.55-4.2-1.8-7-5.25-7-9.55V6l7-2.75Z" />
      <path d="m9.2 12 1.85 1.85 3.9-4.1" />
    </svg>
  );
}

export function PlayIcon(props: IconProps) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" {...props}>
      <path fill="currentColor" d="M8.5 6.45c0-1.05 1.16-1.69 2.06-1.14l8.12 5.02a1.96 1.96 0 0 1 0 3.34l-8.12 5.02c-.9.55-2.06-.09-2.06-1.14V6.45Z" />
    </svg>
  );
}

export function PauseIcon(props: IconProps) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" {...props}>
      <rect x="7" y="5.5" width="3.5" height="13" rx=".75" fill="currentColor" />
      <rect x="13.5" y="5.5" width="3.5" height="13" rx=".75" fill="currentColor" />
    </svg>
  );
}
