# Detección de hojas de tomate sanas y enfermas con visión por computador clásica

Proyecto individual de *Fundamentos de la Visión por Computador* (Universidad de Deusto).

Dada una foto de una hoja de tomate, el sistema dice si parece **sana** (`healthy`) o **con
síntomas de enfermedad** (`diseased`), o responde **«no concluyente»** si la imagen no se parece
a las de entrenamiento. Devuelve también la puntuación del clasificador, que no es una
probabilidad, y las características que más han pesado en ella.

Solo usa visión por computador clásica: segmentación por K-means en el plano cromático
$(a^*, b^*)$, 76 características diseñadas a mano (color, textura, manchas) y un SVM lineal. Sin
redes neuronales ni modelos preentrenados en ninguna etapa; un test lo comprueba en la CI.

**Límite de validez:** solo produce resultados interpretables con un folíolo aislado sobre fondo
liso, fotografiado como en PlantVillage. No es un diagnóstico fitopatológico.

## Resultados

Solución final: variante B, con 50 características de color y manchas y un SVM lineal.

| Conjunto | Resultado de B |
|---|---|
| PlantVillage, test equilibrado (296 imágenes, particiones por hoja) | *Balanced accuracy* 0,939 [0,889; 0,979] |
| PlantDoc (743 fotos de campo) | Analiza el 22,6 %; entre ellas, *balanced accuracy* 0,508 |
| Taiwán (622 imágenes) | Analiza el 36,0 %; entre ellas, *balanced accuracy* 0,414 |
| Fotos propias (97 folíolos sanos, modo ROI) | Acierta 2 de 95 |

Un control con una única característica, la nitidez de la foto, obtiene 0,946 en el mismo test de
PlantVillage. Las condiciones de captura dejan huella, y las pruebas externas muestran que, fuera
de PlantVillage, las decisiones siguen la captura más que los síntomas. El análisis completo está
en la memoria.

## Instalación

Requiere Python ≥ 3.10.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pytest                      # pruebas con datos sintéticos; no necesitan los datasets
```

## Uso

```bash
python scripts/predict.py --image foto.jpg                  # dibuja la ROI con el ratón
python scripts/predict.py --image foto.jpg --roi x,y,w,h    # ROI dada
python scripts/predict.py --image foto.jpg --auto           # modo automático (K-means)
```

Escribe en `reports/inference/` una figura (foto, máscara y regiones candidatas) y un JSON con
la decisión, la puntuación y las cinco mayores contribuciones.

## Datos y reproducción

Los datasets no se versionan. Fuentes, licencias y órdenes de descarga (solo tomate):
[`data/README.md`](data/README.md).

- **PlantVillage**: entrenamiento, validación y test interno, con particiones agrupadas por hoja.
- **PlantDoc** y **Taiwán** (Mendeley Data, DOI 10.17632/ngdgg79rzb.1): pruebas externas, ambas
  CC BY 4.0.
- **Fotos propias**: prueba externa con folíolos sanos sobre tres fondos. Por tamaño no van en el
  zip de la entrega: [`fotos-propias.zip`](https://drive.google.com/file/d/1ZXDJwREhnBb0r7hUxy9u5xIlbPC2wk8c/view) en Drive; se descomprime junto a
  `plant-disease-detection/` y las deja en `data/raw/own/`.

Cada script documenta sus opciones con `--help`. El orden para regenerar cada resultado está en
el anexo B de la memoria, y las decisiones tomadas, con su motivo, en
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## Memoria

Fuentes LaTeX en `memoria/`. Se compila con `cd memoria && latexmk -pdf main.tex`.
Sus figuras y cifras se regeneran con `python scripts/make_memoria_figures.py`.

## Estructura

```text
configs/      parámetros congelados (segmentación, características, pruebas externas)
data/         raw/ (no versionado, solo lectura), processed/ (regenerable), manifiestos
docs/         decisiones, diccionario de características y proceso de desarrollo
experiments/  resultados de cada experimento: métricas, predicciones, figuras
memoria/      memoria del proyecto (LaTeX)
reports/      auditorías de datos e informes ligeros
scripts/      programas de línea de órdenes (auditoría, preparación, entrenamiento, predicción…)
src/          lógica reutilizable: segmentación, características, entrenamiento, inferencia
tests/        pytest con imágenes sintéticas
loop/         pruebas de mutación de los tests
```

El código se ha escrito y revisado con asistentes de IA (Claude Code y Codex), con el
conocimiento del profesor; el proceso está documentado en [`docs/proceso/`](docs/proceso/).
