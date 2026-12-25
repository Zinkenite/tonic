import React, { useEffect, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";

export interface SelectOption {
  value: string;
  label: string;
  hint?: string;
}

interface SelectProps {
  value: string;
  onChange: (value: string) => void;
  options: SelectOption[];
  placeholder?: string;
  prefix?: string;
  size?: "sm" | "md";
  align?: "left" | "right";
  className?: string;
}

export const Select: React.FC<SelectProps> = ({
  value,
  onChange,
  options,
  placeholder = "Select...",
  prefix,
  size = "md",
  align = "left",
  className = "",
}) => {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const handleMouseDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", handleMouseDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleMouseDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [open]);

  const selected = options.find((o) => o.value === value);

  const paddingClass =
    size === "sm" ? "px-2.5 py-1 text-[11px]" : "px-3 py-2 text-xs";

  return (
    <div ref={rootRef} className={`relative ${className}`}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className={`w-full flex items-center justify-between gap-2 rounded-lg bg-[#121721] hover:bg-[#161d2b] border transition-colors cursor-pointer ${paddingClass} ${
          open
            ? "border-[#3a4d70] text-[#f3f6fb]"
            : "border-[#222c3e] hover:border-[#2e3b54] text-[#e6ecf5]"
        }`}
      >
        <span className="flex items-center gap-1.5 truncate">
          {prefix && <span className="text-[#7d889e] shrink-0">{prefix}</span>}
          <span className="truncate font-medium">
            {selected ? selected.label : placeholder}
          </span>
        </span>
        <ChevronDown
          className={`w-3.5 h-3.5 text-[#7d889e] shrink-0 transition-transform ${
            open ? "rotate-180 text-[#c5cfe0]" : ""
          }`}
        />
      </button>

      {open && (
        <div
          className={`absolute mt-1.5 min-w-full w-max max-w-[280px] rounded-xl bg-[#121824] border border-[#263248] shadow-[0_14px_34px_rgba(0,0,0,0.65)] py-1 z-50 overflow-hidden ${
            align === "right" ? "right-0" : "left-0"
          }`}
        >
          <div className="max-h-60 overflow-y-auto">
            {options.map((opt) => {
              const isSelected = opt.value === value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => {
                    onChange(opt.value);
                    setOpen(false);
                  }}
                  className={`w-full flex items-center justify-between gap-3 px-3 py-2 text-left text-xs transition-colors cursor-pointer ${
                    isSelected
                      ? "bg-[#1a2334] text-[#f3f6fb] font-medium"
                      : "text-[#9aa4b8] hover:bg-[#172030] hover:text-[#e6ecf5]"
                  }`}
                >
                  <div className="min-w-0">
                    <div className="truncate">{opt.label}</div>
                    {opt.hint && (
                      <div className="text-[10px] text-[#687389] truncate">
                        {opt.hint}
                      </div>
                    )}
                  </div>
                  {isSelected && (
                    <Check className="w-3.5 h-3.5 text-[#f5b038] shrink-0" />
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
