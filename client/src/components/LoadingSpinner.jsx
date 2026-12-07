import styles from '../styles/LoadingSpinner.module.css';

export default function LoadingSpinner({ label = 'Cocinando…' }) {
  return (
    <div className={styles.wrap} role="status" aria-live="polite">
      <span className={styles.pot} aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}
