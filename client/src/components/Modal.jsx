import { useId } from 'react';
import { createPortal } from 'react-dom';
import useDialog from '../hooks/useDialog';
import { CloseIcon } from './Icons';
import styles from '../styles/Modal.module.css';

/** Diálogo accesible: role="dialog", foco atrapado, Escape y clic fuera. */
export default function Modal({ title, hideTitle = false, onClose, children, className = '', wide = false }) {
  const titleId = useId();
  const dialogRef = useDialog(onClose);

  return createPortal(
    <div
      className={styles.overlay}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose?.();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
        className={`${styles.dialog} ${wide ? styles.wide : ''} ${className}`}
      >
        <button type="button" className={styles.close} onClick={onClose} aria-label="Cerrar">
          <CloseIcon />
        </button>
        <h2 id={titleId} className={hideTitle ? 'sr-only' : styles.title}>
          {title}
        </h2>
        {children}
      </div>
    </div>,
    document.body
  );
}
