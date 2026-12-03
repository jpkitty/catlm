import type { JSX } from "solid-js";
import type { CatStatusKind } from "../lib/format";

interface IconProps {
  size?: number;
  class?: string;
}

export function CatLogoIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 22;
  return (
    <svg
      width={size()}
      height={size()}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      stroke-width="1.8"
      stroke-linecap="round"
      stroke-linejoin="round"
      class={props.class}
      aria-hidden="true"
    >
      <path d="M5 10V4l4 3h6l4-3v6a7 7 0 0 1-14 0Z" />
      <circle cx="9.5" cy="12" r="0.8" fill="currentColor" />
      <circle cx="14.5" cy="12" r="0.8" fill="currentColor" />
      <path d="M11 14.5 12 15.5 13 14.5" />
    </svg>
  );
}

export function CatStatusIcon(props: IconProps & { status: CatStatusKind }): JSX.Element {
  const size = () => props.size ?? 16;
  return (
    <svg
      width={size()}
      height={size()}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      stroke-width="1.9"
      stroke-linecap="round"
      stroke-linejoin="round"
      class={props.class}
      aria-hidden="true"
    >
      <path d="M5 10V4.5L9 7.5h6l4-3V10a7 7 0 0 1-14 0Z" />
      {props.status === "napping" && (
        <>
          <path d="M8.5 12.2c.6.6 1.4.6 2 0" />
          <path d="M13.5 12.2c.6.6 1.4.6 2 0" />
        </>
      )}
      {props.status === "waking" && (
        <>
          <path d="M8.5 12h2" />
          <circle cx="14.5" cy="12" r="0.8" fill="currentColor" />
        </>
      )}
      {props.status === "purring" && (
        <>
          <path d="M8.5 12.4c.6-.7 1.4-.7 2 0" />
          <path d="M13.5 12.4c.6-.7 1.4-.7 2 0" />
          <path d="M10.5 14.8c.9.8 2.1.8 3 0" />
        </>
      )}
      {props.status === "hunting" && (
        <>
          <circle cx="9.5" cy="12" r="1.1" fill="currentColor" />
          <circle cx="14.5" cy="12" r="1.1" fill="currentColor" />
          <path d="M11 15h2" />
        </>
      )}
      {props.status === "error" && (
        <>
          <path d="M8.5 11.2 10.5 13.2M10.5 11.2 8.5 13.2" />
          <path d="M13.5 11.2 15.5 13.2M15.5 11.2 13.5 13.2" />
        </>
      )}
    </svg>
  );
}

export function PlusIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 15;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">
      <path d="M12 5v14M5 12h14" />
    </svg>
  );
}

export function SearchIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">
      <circle cx="11" cy="11" r="7" />
      <path d="m20 20-3.5-3.5" />
    </svg>
  );
}

export function TrashIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6" />
    </svg>
  );
}

export function SendIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M22 2 11 13M22 2l-7 20-4-9-9-4Z" />
    </svg>
  );
}

export function StopIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 13;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <rect x="6" y="6" width="12" height="12" rx="2" />
    </svg>
  );
}

export function SlidersIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 15;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" aria-hidden="true">
      <path d="M4 6h16M4 12h16M4 18h16" />
      <circle cx="9" cy="6" r="2" fill="var(--bg-surface)" />
      <circle cx="15" cy="12" r="2" fill="var(--bg-surface)" />
      <circle cx="10" cy="18" r="2" fill="var(--bg-surface)" />
    </svg>
  );
}

export function FolderIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M3 6a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z" />
    </svg>
  );
}

export function RefreshIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M21 12a9 9 0 1 1-2.64-6.36L21 8" />
      <path d="M21 3v5h-5" />
    </svg>
  );
}

export function CloseIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 15;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">
      <path d="M18 6 6 18M6 6l12 12" />
    </svg>
  );
}

export function DownloadIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M12 3v12m0 0-4-4m4 4 4-4" />
      <path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
    </svg>
  );
}

export function PauseIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 13;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <rect x="6" y="4" width="4" height="16" rx="1" />
      <rect x="14" y="4" width="4" height="16" rx="1" />
    </svg>
  );
}

export function PlayIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 13;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M6 4.5 20 12 6 19.5V4.5Z" />
    </svg>
  );
}

export function CompassIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="9" />
      <path d="m16.24 7.76-2.12 6.36-6.36 2.12 2.12-6.36 6.36-2.12Z" />
    </svg>
  );
}

export function ChatIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2Z" />
    </svg>
  );
}

export function SunIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 12;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class={props.class} aria-hidden="true">
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
    </svg>
  );
}

export function MoonIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 12;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class={props.class} aria-hidden="true">
      <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
    </svg>
  );
}

export function MaximizeIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" class={props.class} aria-hidden="true">
      <path d="M8 3H5a2 2 0 0 0-2 2v3M21 8V5a2 2 0 0 0-2-2h-3M3 16v3a2 2 0 0 0 2 2h3M16 21h3a2 2 0 0 0 2-2v-3" />
    </svg>
  );
}

export function MinimizeIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" class={props.class} aria-hidden="true">
      <path d="M4 14h6v6M20 10h-6V4M14 10l7-7M3 21l7-7" />
    </svg>
  );
}

export function ChevronDownIcon(props: IconProps): JSX.Element {
  const size = () => props.size ?? 14;
  return (
    <svg width={size()} height={size()} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class={props.class} aria-hidden="true">
      <path d="m6 9 6 6 6-6" />
    </svg>
  );
}
