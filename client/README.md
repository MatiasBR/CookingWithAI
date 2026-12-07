# CookingWithAI - Cliente

SPA en React 18 + Vite. El usuario sube fotos o escribe ingredientes, elige cuáles usar y el backend genera una receta con un LLM. Se puede guardar (requiere sesión), descargar en PDF y consultar el recetario en un libro interactivo.

## Requisitos

- Node.js 18+
- Backend de `server/` corriendo (por defecto en `http://localhost:5001`)

## Uso

```bash
cp .env.example .env   # opcional: ajusta VITE_API_URL
npm install
npm run dev            # desarrollo
npm run lint
npm run build          # build de producción en dist/
```

## Configuración

| Variable        | Por defecto             | Descripción                    |
| --------------- | ----------------------- | ------------------------------ |
| `VITE_API_URL`  | `http://localhost:5001` | URL base del backend (sin `/`) |

El QR para abrir la app desde el celular usa `window.location.origin`; para que funcione en la red local, abrí la app con la IP de tu equipo y no con `localhost`.

## Estructura

- `src/api.js`: toda la comunicación con el backend (fetch con cookies y errores normalizados).
- `src/hooks/`: `useRecipeFlow` (flujo detectar → elegir → receta), `useImageFiles`, `useDialog`, `useMediaQuery`.
- `src/components/`: UI (`Composer`, `IngredientPicker`, `RecipeView`, `Book`, `Sidebar`, modales).
- `src/utils/recipe.js`: parseo del texto de la receta.
- Estilos con CSS Modules; variables de diseño en `src/index.css`.
