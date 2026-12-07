import { QRCodeSVG } from 'qrcode.react';
import Modal from './Modal';
import styles from '../styles/QRModal.module.css';

export default function QRModal({ onClose }) {
  const url = window.location.origin;
  return (
    <Modal title="Usar desde el celular" onClose={onClose}>
      <div className={styles.body}>
        <div className={styles.qr}>
          <QRCodeSVG value={url} size={200} title="Código QR para abrir CookingWithAI" />
        </div>
        <p>Escaneá el código para abrir la aplicación en tu teléfono.</p>
        <p className={styles.url}>{url}</p>
      </div>
    </Modal>
  );
}
