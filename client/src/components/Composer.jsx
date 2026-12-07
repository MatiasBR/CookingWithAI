import { useRef, useState } from 'react';
import ImageStrip from './ImageStrip';
import QRModal from './QRModal';
import { ImagePlusIcon, PhoneIcon, SendIcon } from './Icons';
import styles from '../styles/Composer.module.css';

export default function Composer({ text, onTextChange, images, onAddFiles, onRemoveImage, onSubmit, disabled }) {
  const [showQR, setShowQR] = useState(false);
  const fileRef = useRef(null);

  return (
    <form
      className={styles.composer}
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
    >
      <ImageStrip images={images} onRemove={onRemoveImage} />
      <div className={styles.bar}>
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          multiple
          className="sr-only"
          tabIndex={-1}
          aria-hidden="true"
          onChange={(e) => {
            onAddFiles(e.target.files);
            e.target.value = '';
          }}
        />
        <button
          type="button"
          className={styles.iconBtn}
          onClick={() => fileRef.current?.click()}
          aria-label="Agregar fotos de ingredientes"
          title="Agregar fotos"
        >
          <ImagePlusIcon />
        </button>
        <button
          type="button"
          className={styles.iconBtn}
          onClick={() => setShowQR(true)}
          aria-label="Subir fotos desde el celular (código QR)"
          title="Usar desde el celular"
        >
          <PhoneIcon />
        </button>
        <label htmlFor="ingredients-text" className="sr-only">
          Ingredientes
        </label>
        <input
          id="ingredients-text"
          type="text"
          className={styles.input}
          placeholder="Escribí tus ingredientes: tomate, arroz, huevo…"
          value={text}
          onChange={(e) => onTextChange(e.target.value)}
          autoComplete="off"
        />
        <button type="submit" className={styles.send} disabled={disabled} aria-label="Detectar ingredientes">
          <SendIcon />
        </button>
      </div>
      {showQR && <QRModal onClose={() => setShowQR(false)} />}
    </form>
  );
}
