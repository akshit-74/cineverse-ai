const BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";
export async function api(path) {
  const res = await fetch(`${BASE}${path}`);
  const data = await res.json().catch(()=>({detail:"Unexpected server response"}));
  if (!res.ok) throw new Error(data.detail || "Request failed");
  return data;
}
export const img = (path, size="w500") => path ? `https://image.tmdb.org/t/p/${size}${path}` : "";
