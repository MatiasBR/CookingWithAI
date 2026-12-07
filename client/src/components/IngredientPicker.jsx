import styles from '../styles/IngredientPicker.module.css';

export default function IngredientPicker({ ingredients, selected, onToggle, useRag, onUseRagChange, onConfirm, disabled }) {
  return (
    <section className={styles.picker} aria-labelledby="picker-title">
      <h2 id="picker-title">Elegí los ingredientes</h2>
      {ingredients.length === 0 ? (
        <p className={styles.empty}>No se detectaron ingredientes. Probá con otra foto o escribilos a mano.</p>
      ) : (
        <>
          <p className={styles.hint}>Desmarcá los que no quieras usar en tu receta.</p>
          <ul className={styles.chips}>
            {ingredients.map((name) => {
              const on = selected.includes(name);
              return (
                <li key={name}>
                  <button type="button" className={`${styles.chip} ${on ? styles.on : ''}`} aria-pressed={on} onClick={() => onToggle(name)}>
                    {on && <span aria-hidden="true">✓ </span>}
                    {name}
                  </button>
                </li>
              );
            })}
          </ul>
          <label className={styles.toggle}>
            <input type="checkbox" role="switch" checked={useRag} onChange={(e) => onUseRagChange(e.target.checked)} />
            <span className={styles.track} aria-hidden="true" />
            <span>Solo recetas Argentinas</span>
          </label>
          <button type="button" className={styles.confirm} onClick={onConfirm} disabled={disabled || selected.length === 0}>
            Generar receta ({selected.length})
          </button>
        </>
      )}
    </section>
  );
}
