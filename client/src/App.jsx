import { useCallback, useEffect, useRef, useState } from 'react';
import * as api from './api';
import useRecipeFlow from './hooks/useRecipeFlow';
import useImageFiles from './hooks/useImageFiles';
import Sidebar from './components/Sidebar';
import AuthModal from './components/AuthModal';
import Book from './components/Book';
import Composer from './components/Composer';
import IngredientPicker from './components/IngredientPicker';
import RecipeView from './components/RecipeView';
import LoadingSpinner from './components/LoadingSpinner';
import Alert from './components/Alert';
import UserBubble from './components/UserBubble';
import { MenuIcon } from './components/Icons';
import styles from './styles/App.module.css';

export default function App() {
  const [loggedIn, setLoggedIn] = useState(false);
  const [authMode, setAuthMode] = useState(null); // null | 'login' | 'register'
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [bookOpen, setBookOpen] = useState(false);
  const [recipeCount, setRecipeCount] = useState(null);
  const [countTick, setCountTick] = useState(0);
  const [text, setText] = useState('');
  const { images, files, addFiles, removeFile, clear } = useImageFiles();
  const [sent, setSent] = useState(null); // { text, photos } del último envío
  const contentRef = useRef(null);
  const sentUrls = useRef([]);

  const openLogin = useCallback(() => setAuthMode('login'), []);
  const refreshCount = useCallback(() => setCountTick((t) => t + 1), []);
  const flow = useRecipeFlow({ onSaved: refreshCount, onAuthRequired: openLogin });

  useEffect(() => {
    let active = true;
    api.checkSession().then((ok) => {
      if (!active) return;
      setLoggedIn(ok);
      if (!ok) setAuthMode('login');
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!loggedIn) return undefined;
    let active = true;
    api
      .countRecipes()
      .then((n) => active && setRecipeCount(n))
      .catch(() => active && setRecipeCount(null));
    return () => {
      active = false;
    };
  }, [loggedIn, countTick]);

  const handleLogout = async () => {
    try {
      await api.logout();
    } catch {
      // aun si falla la red, la sesión local se considera cerrada
    }
    setLoggedIn(false);
    setSidebarOpen(false);
    setAuthMode('login');
  };

  useEffect(() => () => sentUrls.current.forEach((u) => URL.revokeObjectURL(u)), []);

  // Lleva la vista al contenido nuevo (spinner, ingredientes, receta, error)
  useEffect(() => {
    const el = contentRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
  }, [flow.stage, flow.error]);

  const handleSubmit = () => {
    const trimmed = text.trim();
    if (files.length === 0 && !trimmed) {
      flow.detect([], '');
      return;
    }
    sentUrls.current.forEach((u) => URL.revokeObjectURL(u));
    const photos = files.map((f) => ({ url: URL.createObjectURL(f) }));
    sentUrls.current = photos.map((p) => p.url);
    setSent({ text: trimmed, photos });
    flow.detect(files, trimmed);
    setText('');
    clear();
  };

  const busy = flow.stage === 'detecting' || flow.stage === 'generating';

  return (
    <div className={styles.shell}>
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        loggedIn={loggedIn}
        recipeCount={recipeCount}
        onOpenBook={() => setBookOpen(true)}
        onLogin={() => {
          setSidebarOpen(false);
          openLogin();
        }}
        onLogout={handleLogout}
        onAuthRequired={() => {
          setSidebarOpen(false);
          openLogin();
        }}
      />

      <div className={styles.main}>
        <header className={styles.header}>
          <button
            type="button"
            className={styles.menuBtn}
            onClick={() => setSidebarOpen(true)}
            aria-label="Abrir menú de recetas"
            aria-expanded={sidebarOpen}
            aria-controls="app-sidebar"
          >
            <MenuIcon />
          </button>
          <img src="/icon.png" alt="" className={styles.logo} />
          <div>
            <h1>CookingWithAI</h1>
            <p>¡Las mejores y más rápidas recetas!</p>
          </div>
        </header>

        <main className={styles.content} ref={contentRef}>
          <div className={styles.column}>
            {sent && <UserBubble text={sent.text} photos={sent.photos} />}

            {flow.stage === 'idle' && !flow.error && !sent && (
              <section className={styles.welcome}>
                <h2>¿Qué cocinamos hoy?</h2>
                <ol>
                  <li>Subí fotos de tus ingredientes o escribilos abajo.</li>
                  <li>Elegí cuáles querés usar.</li>
                  <li>Recibí una receta lista para cocinar.</li>
                </ol>
              </section>
            )}

            {flow.stage === 'detecting' && <LoadingSpinner label="Detectando ingredientes…" />}
            {flow.stage === 'generating' && <LoadingSpinner label="Cocinando tu receta…" />}

            {flow.stage === 'selecting' && (
              <IngredientPicker
                ingredients={flow.ingredients}
                selected={flow.selected}
                onToggle={flow.toggleIngredient}
                useRag={flow.useRag}
                onUseRagChange={flow.setUseRag}
                onConfirm={flow.generate}
                disabled={busy}
              />
            )}

            {flow.stage === 'done' && (
              <RecipeView
                recipe={flow.recipe}
                onSave={flow.saveRecipe}
                onDownload={flow.downloadRecipe}
                saveState={flow.save}
                downloadState={flow.download}
              />
            )}

            <Alert kind="error">{flow.error}</Alert>
          </div>
        </main>

        <footer className={styles.footer}>
          <Composer
            text={text}
            onTextChange={setText}
            images={images}
            onAddFiles={addFiles}
            onRemoveImage={removeFile}
            onSubmit={handleSubmit}
            disabled={busy}
          />
        </footer>
      </div>

      {authMode && (
        <AuthModal
          key={authMode}
          mode={authMode}
          onClose={() => setAuthMode(null)}
          onSwitch={() => setAuthMode(authMode === 'login' ? 'register' : 'login')}
          onSuccess={() => {
            if (authMode === 'register') {
              setAuthMode('login');
            } else {
              setLoggedIn(true);
              setAuthMode(null);
            }
          }}
        />
      )}

      {bookOpen && <Book onClose={() => setBookOpen(false)} />}
    </div>
  );
}
