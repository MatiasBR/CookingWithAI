import styles from '../styles/UserBubble.module.css';

/** Eco del mensaje enviado: texto e imágenes. */
export default function UserBubble({ text, photos }) {
  return (
    <div className={styles.row}>
      <div className={styles.bubble}>
        {photos.length > 0 && (
          <ul className={styles.photos} aria-label="Fotos enviadas">
            {photos.map((p, i) => (
              <li key={p.url}>
                <img src={p.url} alt={`Foto enviada ${i + 1}`} />
              </li>
            ))}
          </ul>
        )}
        {text && <p>{text}</p>}
      </div>
    </div>
  );
}
