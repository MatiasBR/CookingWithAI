const BASE = (import.meta.env.VITE_API_URL ?? 'http://localhost:5000').replace(/\/+$/, '');

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

const NETWORK_ERROR = 'No se pudo conectar con el servidor. Intentá de nuevo.';

async function request(path, { method = 'GET', json, body, expect = 'json' } = {}) {
  const init = { method, credentials: 'include' };
  if (json !== undefined) {
    init.headers = { 'Content-Type': 'application/json' };
    init.body = JSON.stringify(json);
  } else if (body) {
    init.body = body;
  }

  let res;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError(NETWORK_ERROR);
  }

  if (!res.ok) {
    let data = null;
    try {
      data = await res.json();
    } catch {
      // cuerpo no JSON
    }
    throw new ApiError(
      data?.error || data?.message || `Error del servidor (${res.status}).`,
      res.status
    );
  }

  if (expect === 'blob') return res.blob();
  try {
    return await res.json();
  } catch {
    throw new ApiError('Respuesta inválida del servidor.', res.status);
  }
}

export async function checkSession() {
  try {
    const data = await request('/check_session');
    return Boolean(data?.logged_in);
  } catch {
    return false;
  }
}

export const login = (email, password) =>
  request('/login', { method: 'POST', json: { email, password } });

export const register = (username, email, password) =>
  request('/register', { method: 'POST', json: { username, email, password } });

export const logout = () => request('/logout', { method: 'POST' });

export async function detectIngredients(files, text) {
  const form = new FormData();
  files.forEach((file) => form.append('images', file));
  if (text) form.append('text', text);
  const data = await request('/ingredientes_detectados', { method: 'POST', body: form });
  if (data.error) throw new ApiError(data.error);
  return Array.isArray(data.response) ? data.response : [];
}

export async function generateRecipe(ingredients, useRag = false) {
  const data = await request('/consulta_ollama', {
    method: 'POST',
    json: { ingredients, use_rag: useRag },
  });
  if (data.error) throw new ApiError(data.error);
  return data.response ?? '';
}

export const saveRecipe = (response) =>
  request('/guardar_receta', { method: 'POST', json: { response } });

export const downloadRecipePdf = (response) =>
  request('/guardar_y_descargar_receta', { method: 'POST', json: { response }, expect: 'blob' });

export const exportRecipes = () => request('/export_recetas', { expect: 'blob' });

export async function getRecipes() {
  try {
    const data = await request('/get_recipes');
    return Array.isArray(data.recetas) ? data.recetas : [];
  } catch (err) {
    if (err.status === 404) return [];
    throw err;
  }
}

export async function countRecipes() {
  const data = await request('/count-recetas');
  return Number(data.count) || 0;
}

/** Dispara la descarga de un Blob en el navegador. */
export function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
