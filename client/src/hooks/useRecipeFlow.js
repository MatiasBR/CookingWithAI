import { useCallback, useState } from 'react';
import * as api from '../api';

const IDLE_ACTION = { busy: false, done: false, error: '' };

/**
 * Flujo: detectar ingredientes -> elegir -> generar receta -> guardar / descargar.
 * stage: 'idle' | 'detecting' | 'selecting' | 'generating' | 'done'
 */
export default function useRecipeFlow({ onSaved, onAuthRequired } = {}) {
  const [stage, setStage] = useState('idle');
  const [error, setError] = useState('');
  const [ingredients, setIngredients] = useState([]);
  const [selected, setSelected] = useState([]);
  const [useRag, setUseRag] = useState(false);
  const [recipe, setRecipe] = useState('');
  const [save, setSave] = useState(IDLE_ACTION);
  const [download, setDownload] = useState(IDLE_ACTION);

  const detect = useCallback(async (files, text) => {
    const trimmed = text.trim();
    if (files.length === 0 && !trimmed) {
      setError('Subí una o más imágenes o escribí algunos ingredientes.');
      return;
    }
    setError('');
    setRecipe('');
    setSelected([]);
    setSave(IDLE_ACTION);
    setDownload(IDLE_ACTION);
    setStage('detecting');
    try {
      const found = await api.detectIngredients(files, trimmed);
      setIngredients(found);
      setSelected(found); // todos marcados por defecto; el usuario desmarca
      setStage('selecting');
    } catch (err) {
      setError(err.message);
      setStage('idle');
    }
  }, []);

  const toggleIngredient = useCallback((name) => {
    setSelected((prev) => (prev.includes(name) ? prev.filter((i) => i !== name) : [...prev, name]));
  }, []);

  const generate = useCallback(async () => {
    if (selected.length === 0) return;
    setError('');
    setStage('generating');
    try {
      const text = await api.generateRecipe(selected, useRag);
      if (!text) throw new Error('El servidor no devolvió ninguna receta.');
      setRecipe(text);
      setSave(IDLE_ACTION);
      setDownload(IDLE_ACTION);
      setStage('done');
    } catch (err) {
      setError(err.message);
      setStage('selecting');
    }
  }, [selected, useRag]);

  const saveRecipe = useCallback(async () => {
    setSave({ busy: true, done: false, error: '' });
    try {
      await api.saveRecipe(recipe);
      setSave({ busy: false, done: true, error: '' });
      onSaved?.();
    } catch (err) {
      if (err.status === 401) onAuthRequired?.();
      setSave({
        busy: false,
        done: false,
        error: err.status === 401 ? 'Iniciá sesión para guardar tus recetas.' : err.message,
      });
    }
  }, [recipe, onSaved, onAuthRequired]);

  const downloadRecipe = useCallback(async () => {
    setDownload({ busy: true, done: false, error: '' });
    try {
      const blob = await api.downloadRecipePdf(recipe);
      api.saveBlob(blob, 'receta.pdf');
      setDownload({ busy: false, done: true, error: '' });
      onSaved?.();
    } catch (err) {
      if (err.status === 401) onAuthRequired?.();
      setDownload({
        busy: false,
        done: false,
        error: err.status === 401 ? 'Iniciá sesión para descargar la receta.' : err.message,
      });
    }
  }, [recipe, onSaved, onAuthRequired]);

  return {
    stage,
    error,
    ingredients,
    selected,
    useRag,
    recipe,
    save,
    download,
    setUseRag,
    detect,
    toggleIngredient,
    generate,
    saveRecipe,
    downloadRecipe,
  };
}
