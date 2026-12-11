/**
 * Optional features, off unless set. docker-compose.yml sets uploads on for local use; the
 * production image sets neither. Each is switched on with an environment variable
 * that Next.js inlines when the frontend is built or the dev server starts, so a change
 * needs a restart (docker compose) or a rebuild (production image).
 */

/**
 * NEXT_PUBLIC_ENABLE_GCS_FETCH=true lets the Explain timeline download further ERA5
 * months from Google Cloud Storage on demand. Experimental, and ERA5 only: ocean models
 * have no remote source. When off, the month-band download buttons are hidden and band
 * clicks do nothing.
 */
export const GCS_FETCH_ENABLED = process.env.NEXT_PUBLIC_ENABLE_GCS_FETCH === "true";

/**
 * NEXT_PUBLIC_ENABLE_UPLOADS=true enables the upload buttons (graph upload in Explore
 * mode, model upload in Explain mode). When off, the buttons stay visible but greyed out.
 */
export const UPLOADS_ENABLED = process.env.NEXT_PUBLIC_ENABLE_UPLOADS === "true";
