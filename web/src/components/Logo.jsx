export function Logo() {
  return (
    <div className="flex items-center gap-3 select-none">
      <svg
        width="36"
        height="36"
        viewBox="0 0 36 36"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
        className="shrink-0"
      >
        <rect
          x="0.75"
          y="0.75"
          width="34.5"
          height="34.5"
          rx="8"
          fill="#12171F"
          stroke="#252F3D"
          strokeWidth="1.5"
        />
        <path d="M7.5 10H22L28 15.8H13.5L7.5 10Z" fill="#F0F4F8" />
        <path d="M28.5 26H14L8 20.2H22.5L28.5 26Z" fill="#6E7C8E" />
        <rect x="5" y="17.1" width="26" height="1.8" rx="0.9" fill="#E07A22" />
        <circle cx="29" cy="18" r="2.2" fill="#F28C33" />
      </svg>
      <div className="leading-none">
        <div className="font-display text-[19px] font-bold tracking-[-0.025em] text-foundry-text">
          Steel<span className="text-ambercore">Sight</span>
        </div>
        <div className="mt-1 font-mono text-[10px] tracking-[0.12em] text-foundry-muted uppercase">
          Bharat Steel · Pune
        </div>
      </div>
    </div>
  )
}
