import { useState } from 'react';
import Alert from './Alert';
import { BookIcon, CloseIcon, DownloadIcon, LoginIcon, LogoutIcon } from './Icons';
import * as api from '../api';
import styles from '../styles/Sidebar.module.css';

export default function Sidebar({ open, onClose, loggedIn, recipeCount, onOpenBook, onLogin, onLogout, onAuthRequired }) {
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState('');

  const handleExport = async () => {
    setError('');
    setExporting(true);
    try {
      const blob = await api.exportRecipes();
      api.saveBlob(blob, 'recetario_personal.pdf');
    } catch (err) {
      if (err.status === 401) onAuthRequired();
      setError(err.status === 401 ? 'Iniciá sesión para descargar tu recetario.' : err.message);
    } finally {
      setExporting(false);
    }
  };

  const openBook = () => {
    if (!loggedIn) {
      onAuthRequired();
      return;
    }
    onClose();
    onOpenBook();
  };

  return (
    <>
      {open && <div className={styles.backdrop} onClick={onClose} aria-hidden="true" />}
      <aside
        id="app-sidebar"
        className={`${styles.sidebar} ${open ? styles.open : ''}`}
        aria-label="Menú de recetas"
        onKeyDown={(e) => {
          if (e.key === 'Escape') onClose();
        }}
      >
        <button type="button" className={styles.closeBtn} onClick={onClose} aria-label="Cerrar menú">
          <CloseIcon />
        </button>
        <div className={styles.intro}>
          <h2>Mis Recetas</h2>
          <p>¡No dejes que se escapen! Guardalas en tu libro para disfrutarlas siempre.</p>
        </div>

        <div className={styles.actions}>
          <button type="button" className={styles.action} onClick={openBook}>
            <BookIcon />
            <span>
              Recetas guardadas
              {loggedIn && recipeCount !== null && <span className={styles.badge}>{recipeCount}</span>}
            </span>
          </button>
          <button type="button" className={styles.action} onClick={handleExport} disabled={exporting || !loggedIn}>
            <DownloadIcon />
            <span>{exporting ? 'Preparando PDF…' : 'Descargar recetas'}</span>
          </button>
          <div aria-live="polite">
            <Alert kind="error">{error}</Alert>
          </div>
        </div>

        <div className={styles.footer}>
          {loggedIn ? (
            <button type="button" className={styles.session} onClick={onLogout}>
              <LogoutIcon /> Cerrar sesión
            </button>
          ) : (
            <button type="button" className={styles.session} onClick={onLogin}>
              <LoginIcon /> Iniciar sesión
            </button>
          )}
        </div>
      </aside>
    </>
  );
}
