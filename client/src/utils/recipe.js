const HEADINGS = [
  { key: 'title', re: /^t[ií]tulo$/i },
  { key: 'ingredients', re: /^ingredientes$/i },
  { key: 'steps', re: /^(preparaci[oó]n|instrucciones)$/i },
  { key: 'tips', re: /^(consejos|tips|nota|[uú]til|[uú]tils)$/i },
];

const clean = (line) =>
  line
    .replace(/[*_#`]/g, '')
    .replace(/^\s*[-•]\s+/, '')
    .trim();

/**
 * Convierte el texto del LLM ("Titulo: ... Ingredientes: ... Preparación: ... Consejos: ...")
 * en { title, ingredients[], steps[], tips[] }.
 */
export function parseRecipe(text = '') {
  const result = { title: '', ingredients: [], steps: [], tips: [] };
  let section = null;
  let fallbackTitle = '';

  const push = (key, value) => {
    if (!value) return;
    if (key === 'title') result.title = result.title || value;
    else result[key].push(value);
  };

  for (const raw of String(text).split('\n')) {
    const line = clean(raw);
    if (!line) continue;
    const m = line.match(/^([^:]{3,20}):\s*(.*)$/);
    const heading = m && HEADINGS.find((h) => h.re.test(m[1].trim()));
    if (heading) {
      section = heading.key;
      push(section, m[2].trim());
    } else if (section) {
      push(section, line);
    } else if (!fallbackTitle) {
      fallbackTitle = line; // solo si el modelo no marca un 'Título:' explícito
    }
  }
  if (!result.title) result.title = fallbackTitle;
  return result;
}
