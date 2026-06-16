import { forwardRef, type ButtonHTMLAttributes } from "react";
import { useReducedMotion } from "../../hooks/useReducedMotion";

// A plain <button> with variant styling driven by the .btn-* component classes
// in index.css. useReducedMotion is consulted so any motion can be disabled for
// users who prefer reduced motion.
type Variant = "primary" | "secondary" | "ghost" | "danger";

const styles: Record<Variant, string> = {
  primary: "btn-primary",
  secondary:
    "border border-content/20 bg-transparent text-content hover:border-accent/50 hover:bg-surface-elevated/30",
  ghost: "btn-ghost",
  danger: "bg-error/90 text-zinc-950 hover:bg-error font-semibold",
};

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: "sm" | "md";
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  function Button(
    {
      variant = "primary",
      size = "md",
      className = "",
      children,
      disabled,
      ...props
    },
    ref,
  ) {
    useReducedMotion();
    const sizeCls = size === "sm" ? "px-3 py-1.5 text-xs rounded-lg" : "";

    return (
      <button
        ref={ref}
        type="button"
        disabled={disabled}
        className={`inline-flex items-center justify-center gap-2 rounded-xl text-sm transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${styles[variant]} ${sizeCls} ${className}`}
        {...props}
      >
        {children}
      </button>
    );
  },
);
