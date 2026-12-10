# Memoria

Compilar: `latexmk -pdf main.tex` (usa biber para la bibliografía; en Overleaf, pdfLaTeX, que
detecta biber solo).

Los recuadros ámbar `\pendiente{...}` indican qué va en cada sección. Para la versión final,
en `main.tex` se deja la macro vacía: `\renewcommand{\pendiente}[1]{}`.

## Presupuesto de páginas (cuerpo ≈ 25)

| Capítulo | Requisito del profesor | Páginas |
|---|---|---|
| 1 Introducción, soluciones existentes y especificación | R1 problema y condiciones | 3,5 |
| 2 Datos y metodología | (base de R1 y R4: sin fugas) | 2,5 |
| 3 Estrategia de la solución | R2 algoritmos y parámetros · R3 diagrama | 6,5 |
| 4 Implementación | R3 código comentado (fragmentos + repo) | 3 |
| 5 Plan de pruebas y resultados | R4 pruebas, ejemplos, resultados | 7 |
| 6 Discusión | — | 1,5 |
| 7 Conclusiones | — | 1 |

Anexos (fuera del presupuesto): A diccionario de características, B ejecución.

## Ficheros

- `main.tex`: preámbulo, portada y orden de capítulos.
- `capitulos/`, `anexos/`: un fichero por capítulo.
- `figuras/`: **todas** las genera `python scripts/make_memoria_figures.py` (figuras nuevas,
  recortes y copias de `experiments/` y `reports/`); no se editan a mano. El origen de cada una
  está en `reports/memoria/figuras.json` y las cifras que la memoria cita y no estaban en otro
  fichero, en `reports/memoria/*.json`.
- `referencias.bib`: solo entradas comprobadas contra su DOI (Crossref o DataCite) o, si no
  tienen, contra su página oficial o su ISBN.

Cada cifra del texto lleva al lado un comentario `% fuente: <fichero>`; si es un cálculo sobre
cifras del repositorio, el comentario incluye la operación.
