import { useMemo } from 'react';
import { parseRecipe } from '../utils/recipe';
import Alert from './Alert';
import { BookIcon, DownloadIcon } from './Icons';
import styles from '../styles/RecipeView.module.css';

export default function RecipeView({ recipe, onSave, onDownload, saveState, downloadState }) {
  const parsed = useMemo(() => parseRecipe(recipe), [recipe]);
  const hasSections = parsed.ingredients.length > 0 || parsed.steps.length > 0;

  return (
    <article className={styles.recipe}>
      <h2 className={styles.title}>{parsed.title || 'Tu receta'}</h2>

      {hasSections ? (
        <>
          {parsed.ingredients.length > 0 && (
            <section>
              <h3>Ingredientes</h3>
              <ul className={styles.bullets}>
                {parsed.ingredients.map((item, i) => (
                  <li key={i}>{item}</li>
                ))}
              </ul>
            </section>
          )}
          {parsed.steps.length > 0 && (
            <section>
              <h3>Preparación</h3>
              <ol className={styles.steps}>
                {parsed.steps.map((item, i) => (
                  <li key={i}>{item.replace(/^\d+[.)]\s*/, '')}</li>
                ))}
              </ol>
            </section>
          )}
          {parsed.tips.length > 0 && (
            <section>
              <h3>Consejos</h3>
              <ul className={styles.bullets}>
                {parsed.tips.map((item, i) => (
                  <li key={i}>{item}</li>
                ))}
              </ul>
            </section>
          )}
        </>
      ) : (
        <p className={styles.raw}>{recipe}</p>
      )}

      <div className={styles.actions}>
        <button type="button" className={styles.primary} onClick={onSave} disabled={saveState.busy || saveState.done}>
          <BookIcon /> {saveState.done ? 'Receta guardada' : saveState.busy ? 'Guardando…' : 'Guardar receta'}
        </button>
        <button type="button" className={styles.secondary} onClick={onDownload} disabled={downloadState.busy}>
          <DownloadIcon /> {downloadState.busy ? 'Preparando PDF…' : 'Descargar receta'}
        </button>
      </div>
      <div className={styles.feedback} aria-live="polite">
        {saveState.done && <Alert kind="success">Receta guardada con éxito.</Alert>}
        {downloadState.done && <Alert kind="success">Receta descargada con éxito.</Alert>}
        {saveState.error && <Alert kind="error">{saveState.error}</Alert>}
        {downloadState.error && <Alert kind="error">{downloadState.error}</Alert>}
      </div>
    </article>
  );
}
