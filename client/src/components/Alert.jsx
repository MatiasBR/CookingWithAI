import styles from '../styles/Alert.module.css';

/** Mensaje de estado. kind: 'error' (assertivo) | 'success' | 'info'. */
export default function Alert({ kind = 'info', children }) {
  if (!children) return null;
  return (
    <p className={`${styles.alert} ${styles[kind]}`} role={kind === 'error' ? 'alert' : 'status'}>
      {children}
    </p>
  );
}
