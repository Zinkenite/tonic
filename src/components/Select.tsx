import React, { useEffect, useId, useRef, useState } from "react";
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
  disabled?: boolean;
  "aria-label"?: string;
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
  disabled = false,
  "aria-label": ariaLabel,
}) => {
  const [open, setOpen] = useState(false);
  const [openUpward, setOpenUpward] = useState(false);
  const [highlightedIndex, setHighlightedIndex] = useState(-1);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const optionRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const listboxId = useId();

  const selectedIndex = options.findIndex((o) => o.value === value);
  const selected = selectedIndex >= 0 ? options[selectedIndex] : undefined;

  const openMenu = (initialIndex?: number) => {
    if (disabled || options.length === 0) return;
    if (rootRef.current) {
      const rect = rootRef.current.getBoundingClientRect();
      const spaceBelow = window.innerHeight - rect.bottom;
      const estimatedHeight = Math.min(250, options.length * 36 + 12);
      setOpenUpward(spaceBelow < estimatedHeight && rect.top > estimatedHeight);
    }
    setHighlightedIndex(
      initialIndex !== undefined
        ? initialIndex
        : selectedIndex >= 0
          ? selectedIndex
          : 0,
    );
    setOpen(true);
  };

  const closeMenu = (restoreFocus = false) => {
    setOpen(false);
    if (restoreFocus) {
      triggerRef.current?.focus();
    }
  };

  useEffect(() => {
    if (!open) return;
    const handleMouseDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        closeMenu(false);
      }
    };
    document.addEventListener("mousedown", handleMouseDown);
    return () => {
      document.removeEventListener("mousedown", handleMouseDown);
    };
  }, [open]);

  useEffect(() => {
    if (!open || highlightedIndex < 0) return;
    optionRefs.current[highlightedIndex]?.scrollIntoView({ block: "nearest" });
  }, [open, highlightedIndex]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (disabled) return;
    if (!open) {
      if (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openMenu();
      }
      return;
    }

    switch (e.key) {
      case "Escape":
        e.preventDefault();
        closeMenu(true);
        break;
      case "Tab":
        closeMenu(false);
        break;
      case "ArrowDown":
        e.preventDefault();
        setHighlightedIndex((i) =>
          options.length === 0 ? -1 : (i + 1) % options.length,
        );
        break;
      case "ArrowUp":
        e.preventDefault();
        setHighlightedIndex((i) =>
          options.length === 0
            ? -1
            : (i - 1 + options.length) % options.length,
        );
        break;
      case "Home":
        e.preventDefault();
        setHighlightedIndex(0);
        break;
      case "End":
        e.preventDefault();
        setHighlightedIndex(options.length - 1);
        break;
      case "Enter":
      case " ":
        e.preventDefault();
        if (highlightedIndex >= 0 && highlightedIndex < options.length) {
          onChange(options[highlightedIndex].value);
          closeMenu(true);
        }
        break;
    }
  };

  const paddingClass =
    size === "sm" ? "px-2.5 py-1 text-[11px]" : "px-3 py-2 text-xs";

  return (
    <div ref={rootRef} className={`relative ${className}`} onKeyDown={handleKeyDown}>
      <button
        ref={triggerRef}
        type="button"
        disabled={disabled}
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listboxId : undefined}
        onClick={() => (open ? closeMenu(false) : openMenu())}
        className={`w-full flex items-center justify-between gap-2 rounded-lg bg-[#121721] hover:bg-[#161d2b] border transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#f5a623]/60 ${paddingClass} ${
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
          id={listboxId}
          role="listbox"
          className={`absolute min-w-full w-max max-w-[300px] rounded-xl bg-[#121824] border border-[#263248] shadow-[0_14px_34px_rgba(0,0,0,0.65)] py-1 z-50 overflow-hidden ${
            openUpward ? "bottom-full mb-1.5" : "top-full mt-1.5"
          } ${align === "right" ? "right-0" : "left-0"}`}
        >
          <div className="max-h-60 overflow-y-auto">
            {options.map((opt, idx) => {
              const isSelected = opt.value === value;
              const isHighlighted = idx === highlightedIndex;
              return (
                <button
                  key={opt.value}
                  ref={(el) => {
                    optionRefs.current[idx] = el;
                  }}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  onMouseEnter={() => setHighlightedIndex(idx)}
                  onClick={() => {
                    onChange(opt.value);
                    closeMenu(true);
                  }}
                  className={`w-full flex items-center justify-between gap-3 px-3 py-2 text-left text-xs transition-colors cursor-pointer ${
                    isHighlighted
                      ? "bg-[#1d273b] text-[#f3f6fb]"
                      : isSelected
                        ? "bg-[#172030] text-[#f3f6fb] font-medium"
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
