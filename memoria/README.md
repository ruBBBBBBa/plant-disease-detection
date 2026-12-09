# Memoria — esqueleto

Compilar: `latexmk -pdf main.tex` (o subir la carpeta a Overleaf con pdfLaTeX).

Los recuadros ámbar `\pendiente{...}` indican qué va en cada sección. Para la versión final,
en `main.tex` se deja la macro vacía: `\renewcommand{\pendiente}[1]{}`.

## Presupuesto de páginas (cuerpo ≈ 25)

| Capítulo | Requisito del profesor | Páginas |
|---|---|---|
| 1 Introducción y especificación | R1 problema y condiciones | 2,5 |
| 2 Datos y metodología | (base de R1 y R4: sin fugas) | 3 |
| 3 Estrategia de la solución | R2 algoritmos y parámetros · R3 diagrama | 7 |
| 4 Implementación | R3 código comentado (fragmentos + repo) | 3 |
| 5 Plan de pruebas y resultados | R4 pruebas, ejemplos, resultados | 7 |
| 6 Discusión | — | 1,5 |
| 7 Conclusiones | — | 1 |

Anexos (fuera del presupuesto): A diccionario de características, B ejecución.

## Ficheros

- `main.tex`: preámbulo, portada y orden de capítulos. Completar `\autor` y `\grado`.
- `capitulos/`, `anexos/`: un fichero por capítulo.
- `figuras/`: figuras ya incluidas (salen de `experiments/` y `reports/` del repositorio).
- `referencias.bib`: PlantVillage, PlantDoc y dataset de Taiwán.
