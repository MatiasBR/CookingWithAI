import { CloseIcon } from './Icons';
import styles from '../styles/Composer.module.css';

export default function ImageStrip({ images, onRemove }) {
  if (images.length === 0) return null;
  return (
    <ul className={styles.strip} aria-label="Imágenes seleccionadas">
      {images.map((img, i) => (
        <li key={img.id} className={styles.thumb}>
          <img src={img.url} alt={`Foto de ingredientes ${i + 1}: ${img.file.name}`} />
          <button
            type="button"
            className={styles.remove}
            onClick={() => onRemove(img.id)}
            aria-label={`Quitar imagen ${i + 1}`}
          >
            <CloseIcon />
          </button>
        </li>
      ))}
    </ul>
  );
}
