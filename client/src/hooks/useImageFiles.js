import { useCallback, useEffect, useRef, useState } from 'react';

/** Mantiene archivos de imagen con sus object URLs y los libera correctamente. */
export default function useImageFiles() {
  const [items, setItems] = useState([]); // [{ id, file, url }]
  const itemsRef = useRef(items);
  const nextId = useRef(0);

  useEffect(() => {
    itemsRef.current = items;
  }, [items]);

  useEffect(
    () => () => itemsRef.current.forEach((item) => URL.revokeObjectURL(item.url)),
    []
  );

  const addFiles = useCallback((fileList) => {
    const added = Array.from(fileList)
      .filter((f) => f.type.startsWith('image/'))
      .map((file) => ({ id: nextId.current++, file, url: URL.createObjectURL(file) }));
    if (added.length) setItems((prev) => [...prev, ...added]);
  }, []);

  const removeFile = useCallback((id) => {
    setItems((prev) => {
      const target = prev.find((i) => i.id === id);
      if (target) URL.revokeObjectURL(target.url);
      return prev.filter((i) => i.id !== id);
    });
  }, []);

  const clear = useCallback(() => {
    setItems((prev) => {
      prev.forEach((i) => URL.revokeObjectURL(i.url));
      return [];
    });
  }, []);

  return { images: items, files: items.map((i) => i.file), addFiles, removeFile, clear };
}
