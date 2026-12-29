/** Original geometric logo representing document intelligence & evidence traceability. */

export function BrandMark({ size = 28 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <rect width="32" height="32" rx="7" fill="#183240" />
      <path
        d="M9 8.5h9l5 5V23a1.5 1.5 0 0 1-1.5 1.5h-11A1.5 1.5 0 0 1 9 23V8.5Z"
        stroke="#CBD5E1"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <path d="M17.5 8.5v5.5H23" stroke="#CBD5E1" strokeWidth="1.6" strokeLinejoin="round" />
      <circle cx="13.2" cy="18.2" r="2" fill="#2DD4BF" />
      <circle cx="19.1" cy="15.7" r="1.6" fill="#99F6E4" />
      <path d="M14.9 17.5l2.7-1.1" stroke="#2DD4BF" strokeWidth="1.5" strokeLinecap="round" />
      <path d="M12.2 21.5h7.6" stroke="#64748B" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  );
}

export function BrandWordmark({ collapsed = false }: { collapsed?: boolean }) {
  return (
    <div className="flex items-center gap-2.5 select-none min-w-0">
      <BrandMark size={28} />
      {!collapsed && (
        <div className="flex items-baseline gap-1 min-w-0">
          <span className="text-[15px] font-semibold tracking-[-0.01em] text-white">
            CareTrace
          </span>
          <span className="text-[11px] font-mono font-medium uppercase tracking-wider text-teal-300/90">
            AI
          </span>
        </div>
      )}
    </div>
  );
}
