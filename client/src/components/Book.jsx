import { useCallback, useEffect, useMemo, useState } from 'react';
import Modal from './Modal';
import Alert from './Alert';
import LoadingSpinner from './LoadingSpinner';
import { ArrowLeftIcon, ArrowRightIcon } from './Icons';
import useMediaQuery from '../hooks/useMediaQuery';
import * as api from '../api';
import { parseRecipe } from '../utils/recipe';
import styles from '../styles/Book.module.css';

function RecipePage({ recipe }) {
  const parsed = useMemo(() => parseRecipe(recipe.descripcion), [recipe.descripcion]);
  const title = parsed.title || recipe.titulo;
  return (
    <div className={styles.recipePage}>
      <h3>{title}</h3>
      {parsed.ingredients.length > 0 && (
        <>
          <h4>Ingredientes</h4>
          <ul>
            {parsed.ingredients.map((x, i) => (
              <li key={i}>{x}</li>
            ))}
          </ul>
        </>
      )}
      {parsed.steps.length > 0 && (
        <>
          <h4>Preparación</h4>
          <ol>
            {parsed.steps.map((x, i) => (
              <li key={i}>{x.replace(/^\d+[.)]\s*/, '')}</li>
            ))}
          </ol>
        </>
      )}
      {parsed.tips.length > 0 && (
        <>
          <h4>Consejos</h4>
          <ul>
            {parsed.tips.map((x, i) => (
              <li key={i}>{x}</li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

function Page({ page }) {
  if (page.type === 'cover') return <img className={styles.coverImg} src="/tapa.png" alt="Tapa del recetario" />;
  if (page.type === 'back') return <img className={styles.coverImg} src="/contratapa.png" alt="Contratapa del recetario" />;
  if (page.type === 'blank') return null;
  return <RecipePage recipe={page.recipe} />;
}

export default function Book({ onClose }) {
  const [recipes, setRecipes] = useState([]);
  const [status, setStatus] = useState('loading'); // loading | ready | error
  const [error, setError] = useState('');
  const [position, setPosition] = useState(0); // desktop: hojas dadas vuelta; móvil: índice de página
  const isSpread = useMediaQuery('(min-width: 900px)');

  const load = useCallback(async () => {
    setStatus('loading');
    setError('');
    try {
      const list = await api.getRecipes();
      // Eliminar duplicados por id
      setRecipes([...new Map(list.map((r) => [r.id, r])).values()]);
      setStatus('ready');
    } catch (err) {
      setError(err.status === 401 ? 'Iniciá sesión para ver tus recetas.' : err.message);
      setStatus('error');
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  // Portada + recetas + contraportada (= count + 2 páginas), con hoja en blanco si hace falta
  const pages = useMemo(() => {
    const list = [{ type: 'cover' }, ...recipes.map((recipe) => ({ type: 'recipe', recipe }))];
    if ((list.length + 1) % 2 !== 0) list.push({ type: 'blank' });
    list.push({ type: 'back' });
    return list;
  }, [recipes]);

  const singlePages = useMemo(() => pages.filter((p) => p.type !== 'blank'), [pages]);
  const sheetCount = pages.length / 2;
  const max = isSpread ? sheetCount : singlePages.length - 1;
  const pos = Math.min(position, max);

  const go = useCallback((delta) => setPosition((p) => Math.max(0, Math.min(max, Math.min(p, max) + delta))), [max]);

  useEffect(() => {
    if (status !== 'ready') return undefined;
    const onKey = (e) => {
      if (e.key === 'ArrowRight') go(1);
      if (e.key === 'ArrowLeft') go(-1);
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [status, go]);

  let shift = '0%';
  if (pos === sheetCount) shift = '100%';
  else if (pos > 0) shift = '50%';

  const label = isSpread
    ? pos === 0
      ? 'Tapa'
      : pos === sheetCount
        ? 'Contratapa'
        : `Hoja ${pos} de ${sheetCount - 1}`
    : `Página ${pos + 1} de ${singlePages.length}`;

  return (
    <Modal title="Mis recetas guardadas" onClose={onClose} wide>
      {status === 'loading' && <LoadingSpinner label="Abriendo tu recetario…" />}

      {status === 'error' && (
        <div className={styles.state}>
          <Alert kind="error">{error}</Alert>
          <button type="button" className={styles.retry} onClick={load}>
            Reintentar
          </button>
        </div>
      )}

      {status === 'ready' && recipes.length === 0 && (
        <p className={styles.empty}>Todavía no guardaste recetas. Generá una y tocá &quot;Guardar receta&quot;.</p>
      )}

      {status === 'ready' && recipes.length > 0 && (
        <>
          <div className={styles.stage}>
            {isSpread ? (
              <div className={styles.book} style={{ transform: `translateX(${shift})` }}>
                {Array.from({ length: sheetCount }, (_, i) => {
                  const flipped = i < pos;
                  return (
                    <div
                      key={i}
                      className={`${styles.sheet} ${flipped ? styles.flipped : ''}`}
                      style={{ zIndex: flipped ? i + 1 : sheetCount - i }}
                    >
                      <div className={styles.face} aria-hidden={flipped}>
                        <Page page={pages[2 * i]} />
                      </div>
                      <div className={`${styles.face} ${styles.backFace}`} aria-hidden={!flipped}>
                        <Page page={pages[2 * i + 1]} />
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className={styles.single}>
                <Page page={singlePages[pos]} />
              </div>
            )}
          </div>
          <nav className={styles.nav} aria-label="Navegación del recetario">
            <button type="button" className={styles.navBtn} onClick={() => go(-1)} disabled={pos === 0} aria-label="Página anterior">
              <ArrowLeftIcon />
            </button>
            <span className={styles.label} aria-live="polite">
              {label}
            </span>
            <button type="button" className={styles.navBtn} onClick={() => go(1)} disabled={pos === max} aria-label="Página siguiente">
              <ArrowRightIcon />
            </button>
          </nav>
        </>
      )}
    </Modal>
  );
}
