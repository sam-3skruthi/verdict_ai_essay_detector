/* Talks to the detector. In development Vite proxies /api to the Python
   service on port 8000. */

const BASE = import.meta.env.VITE_API_URL ?? "/api";

export async function analyse(text) {
  const response = await fetch(`${BASE}/analyse`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? "The detector could not be reached.");
  }
  return response.json();
}

export async function about() {
  const response = await fetch(`${BASE}/about`);
  if (!response.ok) throw new Error("Could not load the detector's limitations.");
  return response.json();
}
