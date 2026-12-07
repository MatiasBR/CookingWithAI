import { useState } from 'react';
import Modal from './Modal';
import Alert from './Alert';
import * as api from '../api';
import styles from '../styles/Auth.module.css';

const FIELDS = {
  username: { label: 'Usuario', type: 'text', autoComplete: 'username' },
  email: { label: 'Email', type: 'email', autoComplete: 'email' },
  password: { label: 'Contraseña', type: 'password', autoComplete: 'current-password' },
};

/**
 * Modal de login o registro (mode: 'login' | 'register').
 */
export default function AuthModal({ mode, onClose, onSuccess, onSwitch }) {
  const isLogin = mode === 'login';
  const fields = isLogin ? ['email', 'password'] : ['username', 'email', 'password'];
  const [values, setValues] = useState({ username: '', email: '', password: '' });
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError('');
    setBusy(true);
    try {
      if (isLogin) await api.login(values.email, values.password);
      else await api.register(values.username, values.email, values.password);
      onSuccess();
    } catch (err) {
      setError(err.message || (isLogin ? 'No se pudo iniciar sesión.' : 'No se pudo registrar.'));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal title={isLogin ? 'Iniciar sesión' : 'Crear cuenta'} onClose={onClose}>
      <p className={styles.intro}>
        {isLogin
          ? 'Ingresá para guardar tus recetas y armar tu recetario.'
          : 'Registrate y guardá tus recetas favoritas.'}
      </p>
      <form onSubmit={handleSubmit} className={styles.form}>
        {fields.map((name, i) => {
          const f = FIELDS[name];
          const id = `auth-${mode}-${name}`;
          return (
            <div key={name} className={styles.field}>
              <label htmlFor={id}>{f.label}</label>
              <input
                id={id}
                type={f.type}
                value={values[name]}
                onChange={(e) => setValues((v) => ({ ...v, [name]: e.target.value }))}
                autoComplete={name === 'password' && !isLogin ? 'new-password' : f.autoComplete}
                required
                minLength={name === 'password' && !isLogin ? 6 : undefined}
                data-autofocus={i === 0 ? '' : undefined}
              />
            </div>
          );
        })}
        <Alert kind="error">{error}</Alert>
        <button type="submit" className={styles.primary} disabled={busy}>
          {busy ? 'Un momento…' : isLogin ? 'Ingresar' : 'Registrarme'}
        </button>
        <button type="button" className={styles.secondary} onClick={onSwitch}>
          {isLogin ? '¿No tenés cuenta? Registrate' : 'Ya tengo cuenta: iniciar sesión'}
        </button>
      </form>
    </Modal>
  );
}
