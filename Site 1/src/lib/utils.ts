import { clsx, type ClassValue } from "clsx";

/**
 * Joins class names (clsx). The site's components join their own class names, never conflicting Tailwind
 * utilities, so there's nothing for tailwind-merge to resolve.
 */
export function cn(...inputs: ClassValue[]) {
  return clsx(inputs);
}

/** Two-digit index ("07"), as used for numbering across the site. */
export const pad = (n: number) => String(n).padStart(2, "0");
