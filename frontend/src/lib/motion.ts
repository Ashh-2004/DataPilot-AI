import type { Transition, Variants } from "framer-motion";

/**
 * Central DataPilot AI motion system.
 * Calibrated for calm, deliberate analytical transitions without layout shifts.
 */

export const DURATION = {
  fast: 0.16,
  standard: 0.26,
  spatial: 0.42,
} as const;

export const EASE_OUT: [number, number, number, number] = [0.22, 1, 0.36, 1];
export const EASE_SMOOTH: [number, number, number, number] = [0.4, 0, 0.2, 1];

export const transitionFast: Transition = {
  duration: DURATION.fast,
  ease: EASE_OUT,
};

export const transitionStandard: Transition = {
  duration: DURATION.standard,
  ease: EASE_OUT,
};

export const transitionSpatial: Transition = {
  duration: DURATION.spatial,
  ease: EASE_OUT,
};

export const springNav: Transition = {
  type: "spring",
  stiffness: 420,
  damping: 36,
  mass: 0.8,
};

export const pageTransitionVariants: Variants = {
  initial: { opacity: 0, y: 6 },
  animate: {
    opacity: 1,
    y: 0,
    transition: transitionStandard,
  },
  exit: {
    opacity: 0,
    y: -4,
    transition: transitionFast,
  },
};

export const staggerContainerVariants: Variants = {
  initial: {},
  animate: {
    transition: {
      staggerChildren: 0.045,
      delayChildren: 0.02,
    },
  },
};

export const staggerItemVariants: Variants = {
  initial: { opacity: 0, y: 8 },
  animate: {
    opacity: 1,
    y: 0,
    transition: transitionStandard,
  },
};

export const modalBackdropVariants: Variants = {
  initial: { opacity: 0 },
  animate: { opacity: 1, transition: transitionFast },
  exit: { opacity: 0, transition: transitionFast },
};

export const modalContentVariants: Variants = {
  initial: { opacity: 0, scale: 0.97, y: 8 },
  animate: {
    opacity: 1,
    scale: 1,
    y: 0,
    transition: transitionStandard,
  },
  exit: {
    opacity: 0,
    scale: 0.98,
    y: 4,
    transition: transitionFast,
  },
};

export const popoverVariants: Variants = {
  initial: { opacity: 0, y: -6, scale: 0.98 },
  animate: {
    opacity: 1,
    y: 0,
    scale: 1,
    transition: transitionFast,
  },
  exit: {
    opacity: 0,
    y: -4,
    scale: 0.98,
    transition: transitionFast,
  },
};

export const expandCollapseVariants: Variants = {
  initial: { opacity: 0, height: 0 },
  animate: {
    opacity: 1,
    height: "auto",
    transition: {
      height: { duration: 0.24, ease: EASE_OUT },
      opacity: { duration: 0.18, delay: 0.04 },
    },
  },
  exit: {
    opacity: 0,
    height: 0,
    transition: {
      opacity: { duration: 0.12 },
      height: { duration: 0.2, ease: EASE_SMOOTH },
    },
  },
};
