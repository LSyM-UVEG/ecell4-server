# Spatiocyte CUDA

Implementación posterior, todavía no disponible. Primera plataforma: NVIDIA.
Compartirá contrato y pruebas físicas con `../threads`, con almacenamiento y
planificación propios de GPU. No dependerá del servidor HTTP ni del renderizador.

Usar CUDA para cálculo; los shaders de visualización siguen en `projects/web`.
La GPU debe conservar estado, ocupación, RNG y colas entre pasos para evitar
copias CPU/GPU por molécula. Diseñar y medir primero particionado espacial,
accesos contiguos, propuestas y resolución de conflictos por fases.

Los patrones de gráficos (rejillas, ordenamiento espacial, compactación y BVH
para geometría irregular) pueden ser útiles. El ray tracing y la teselación no
sustituyen el calendario de eventos ni las reglas de difusión/reacción en una
red. Introducirlos solo si una medida demuestra que resuelven un cuello de botella.
