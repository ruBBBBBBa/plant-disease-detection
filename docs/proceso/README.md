# Proceso de desarrollo

Esta carpeta documenta **cómo se desarrolló** el proyecto, no el proyecto en sí. Para el proyecto,
ver el [README principal](../../README.md), la memoria (`memoria/`) y el registro de decisiones
([`../DECISIONS.md`](../DECISIONS.md)).

El código se escribió y revisó con asistentes de programación basados en IA (Claude Code y Codex),
con el conocimiento del profesor. Cada unidad de trabajo fue una tarea con su rama: un asistente la
implementaba, el otro la revisaba y el autor decidía y hacía el merge.

| Fichero | Qué es |
|---|---|
| `PROJECT_CONTEXT.md` | Planteamiento inicial del proyecto: enunciado, alcance y reglas de datos |
| `AGENTS.md` | Reglas comunes para los asistentes y criterios de revisión |
| `CLAUDE.md` | Instrucciones del asistente que implementaba las tareas |
| `WORKFLOW.md` | Ciclo de trabajo por tareas y bucle de pruebas de mutación |
| `tareas/` | Una ficha por tarea (T00b–T08) con objetivo, alcance y entrega |
| `pull_request_template.md` | Plantilla de los PR de cada tarea |

Estos documentos se movieron aquí al terminar el proyecto. Las rutas que citan dentro
(`docs/tasks/`, `AGENTS.md` en la raíz…) son las de entonces.

El bucle de pruebas de mutación sigue en `loop/`, porque es código con sus propios tests
(`tests/test_loop_*.py`); su funcionamiento se describe en `WORKFLOW.md` y en las decisiones D038
y D039.
