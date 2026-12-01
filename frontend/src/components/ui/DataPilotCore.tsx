import React from "react";
import { motion, useReducedMotion } from "framer-motion";

export type CoreState =
  | "idle"
  | "waiting"
  | "planning"
  | "executing"
  | "analyzing"
  | "completed"
  | "failed";

interface DataPilotCoreProps {
  state?: CoreState;
  size?: "sm" | "md" | "lg";
  label?: string;
  className?: string;
}

const SIZE_MAP = {
  sm: { box: "h-9 w-9", core: "h-4 w-4" },
  md: { box: "h-16 w-16", core: "h-7 w-7" },
  lg: { box: "h-24 w-24", core: "h-11 w-11" },
};

const STATE_PALETTE: Record<
  CoreState,
  { primary: string; secondary: string; glowOpacity: number }
> = {
  idle: { primary: "#D4A359", secondary: "#E8C991", glowOpacity: 0.24 },
  waiting: { primary: "#D4A359", secondary: "#E8C991", glowOpacity: 0.2 },
  planning: { primary: "#D4A359", secondary: "#F2E2C4", glowOpacity: 0.44 },
  executing: { primary: "#DFB574", secondary: "#D4A359", glowOpacity: 0.48 },
  analyzing: { primary: "#D4A359", secondary: "#6BA38A", glowOpacity: 0.46 },
  completed: { primary: "#4CA87A", secondary: "#D4A359", glowOpacity: 0.3 },
  failed: { primary: "#D96B6B", secondary: "#D49A45", glowOpacity: 0.34 },
};

/**
 * Translucent editorial analytical core.
 * Layered graphite glass depth with warm amber illumination and state choreography.
 */
export const DataPilotCore: React.FC<DataPilotCoreProps> = ({
  state = "idle",
  size = "md",
  label,
  className = "",
}) => {
  const prefersReduced = useReducedMotion();
  const dims = SIZE_MAP[size];
  const palette = STATE_PALETTE[state];

  const isProcessing =
    state === "planning" || state === "executing" || state === "analyzing";

  const ringDuration = isProcessing ? 6 : 18;
  const innerDuration = isProcessing ? 4.2 : 13;

  return (
    <div
      className={`relative inline-flex flex-col items-center justify-center select-none ${className}`}
      aria-label={label || `DataPilot analytical core (${state})`}
    >
      <div className={`relative flex items-center justify-center ${dims.box}`}>
        {/* Outer atmospheric illumination */}
        <motion.div
          aria-hidden="true"
          className="pointer-events-none absolute -inset-2 rounded-full blur-xl"
          animate={
            prefersReduced
              ? { opacity: palette.glowOpacity }
              : {
                  opacity: isProcessing
                    ? [palette.glowOpacity * 0.75, palette.glowOpacity, palette.glowOpacity * 0.75]
                    : [palette.glowOpacity * 0.8, palette.glowOpacity, palette.glowOpacity * 0.8],
                  scale: isProcessing ? [0.96, 1.06, 0.96] : [0.98, 1.02, 0.98],
                }
          }
          transition={{
            duration: isProcessing ? 2.2 : 5,
            repeat: Infinity,
            ease: "easeInOut",
          }}
          style={{
            background: `radial-gradient(circle, ${palette.primary} 0%, ${palette.secondary}33 55%, transparent 75%)`,
          }}
        />

        {/* Translucent outer glass sphere */}
        <div
          aria-hidden="true"
          className="relative flex h-full w-full items-center justify-center overflow-hidden rounded-full border border-[#F4F1EA]/15 bg-[#14161A]/80 shadow-[inset_0_1px_1px_rgba(244,241,234,0.18),0_10px_28px_rgba(0,0,0,0.5)] backdrop-blur-md"
        >
          <motion.div
            className="absolute inset-1 rounded-full opacity-70 blur-[3px]"
            animate={prefersReduced ? undefined : { rotate: 360 }}
            transition={{
              duration: ringDuration,
              repeat: Infinity,
              ease: "linear",
            }}
            style={{
              background: `conic-gradient(from 0deg, transparent 0deg, ${palette.primary}66 90deg, transparent 180deg, ${palette.secondary}44 270deg, transparent 360deg)`,
            }}
          />

          <motion.div
            className="absolute inset-2 rounded-full opacity-60"
            animate={prefersReduced ? undefined : { rotate: -360 }}
            transition={{
              duration: innerDuration,
              repeat: Infinity,
              ease: "linear",
            }}
            style={{
              background: `radial-gradient(circle at 28% 28%, ${palette.secondary}88 0%, transparent 55%)`,
            }}
          />

          <motion.svg
            viewBox="0 0 100 100"
            className="absolute inset-0 h-full w-full"
            fill="none"
            animate={prefersReduced ? undefined : { rotate: 360 }}
            transition={{
              duration: ringDuration * 1.4,
              repeat: Infinity,
              ease: "linear",
            }}
          >
            <circle
              cx="50"
              cy="50"
              r="42"
              stroke={palette.primary}
              strokeOpacity="0.55"
              strokeWidth="1.5"
              strokeDasharray="48 28 14 24"
              strokeLinecap="round"
            />
          </motion.svg>

          <motion.div
            className={`relative rounded-full ${dims.core}`}
            animate={
              prefersReduced
                ? { scale: 1 }
                : {
                    scale: isProcessing ? [0.92, 1.08, 0.92] : [0.98, 1.02, 0.98],
                  }
            }
            transition={{
              duration: isProcessing ? 1.8 : 4.4,
              repeat: Infinity,
              ease: "easeInOut",
            }}
            style={{
              background: `radial-gradient(circle at 32% 30%, #F4F1EA 0%, ${palette.secondary} 36%, ${palette.primary} 72%, rgba(13,14,17,0.94) 100%)`,
              boxShadow: `0 0 16px ${palette.primary}55, inset 0 1px 2px rgba(255,255,255,0.45)`,
            }}
          />
        </div>
      </div>

      {label && (
        <span className="mt-2.5 text-[11px] font-medium text-[#B5B0A6]">
          {label}
        </span>
      )}
    </div>
  );
};
