# Plan de ejecución e integración

## Flujo técnico

```mermaid
flowchart TD
  A["HaGRID y manifiesto"] --> B["MobileNetV2 PyTorch"]
  B --> C["Métricas en Test"]
  B --> D["ExecuTorch Float32"]
  D --> E["Benchmark CPU"]
  D --> F["Interfaz de predicción en Colab"]
```

La [configuración](configs/config.json), [los contratos](contracts/v1/README.md) y el código compartido de [`src/gestify`](src/gestify/) definen el intercambio entre frentes:

- **Datos y evaluación** genera el manifiesto con [`scripts/prepare_dataset.py`](scripts/prepare_dataset.py) y evalúa en Test el checkpoint que entrega el frente de entrenamiento.
- **Entrenamiento** recupera o regenera el `.pth` de la época seleccionada en Valid y lo sube a `models/` con su SHA-256.
- **Exportación** puede probar el entorno con un modelo provisional (`python scripts/check_setup.py --make-placeholder`) mientras llega el definitivo.
- **Interfaz** puede preparar la interfaz con el contrato de predicción y el modelo provisional, e integrar el `.pte` definitivo después de la prueba de paridad.

Mantener separados el entorno del entrenamiento y el de exportación: `executorch` 1.6.0 exige `torch` 2.15.0. Las versiones comprobadas están en [requirements](requirements/).

## Cronograma

| Fecha de diciembre de 2026 | Hitos y salidas |
|---|---|
| **3 y 4** | Línea base verificada y revisión de avance con el profesor. |
| **6** | Repositorios unificados. Revisión del cuaderno de Colab actualizado y asignación de frentes. |
| **7** | Checkpoint en `models/` con SHA-256. Manifiesto generado. Entorno ExecuTorch e interfaz en paralelo con modelo provisional. |
| **8** | Reporte de Test. `.pte` definitivo con paridad. Interfaz con el modelo real. |
| **9** | Benchmark de tamaño, RAM y latencia. README con resultados. Diapositivas por frente. |
| **10** | Integración final, verificación de artefactos y ensayo con muestras de Test elegidas al azar. |
| **11** | Entrega y sustentación del grupo. |

## Dependencias y riesgos

| Riesgo observado o previsto | Paso de resolución | Frente |
|---|---|---|
| El `.pth` figura guardado en la sesión de Colab y su copia utilizable falta verificar | Recuperar, calcular SHA-256 y probar carga. Si no es recuperable, reentrenar con la revisión fijada del dataset y documentarlo. | Entrenamiento |
| La corrida original no fijó la revisión del dataset | La revisión fijada (`70afa88…`) es la versión actual del dataset, sin cambios desde mayo de 2023, así que coincide con la que usó la corrida; confirmar con el manifiesto. | Datos y evaluación |
| HaGRID sin ID por participante | Declarar el alcance por imagen y evitar generalizaciones por sujeto. | Datos y evaluación |
| Errores al cerrar workers del DataLoader en Colab | Son avisos al cerrar procesos; si molestan, usar `num_workers=0` o `persistent_workers=True`. | Entrenamiento |
| Compatibilidad de exportación | Usar las versiones de `requirements/export.txt` en una sesión aparte y registrar paridad. | Exportación |
| En FP32 el `.pte` apenas reduce el tamaño (prueba del 3 de diciembre: 9,20 → 8,93 MB) | Exportar también una versión INT8 opcional para mostrar la reducción de memoria. | Exportación |
| Sesión de Colab desconectada o sin GPU durante la sustentación | La interfaz debe correr en CPU con el `.pte`; verificarla el 10 de diciembre y grabar un video de respaldo. | Interfaz |

Las dependencias operativas, esfuerzo y estados están en [TASKS](TASKS.md). La revisión por PR y los traspasos están en [INTEGRACION_EQUIPO](docs/INTEGRACION_EQUIPO.md).
