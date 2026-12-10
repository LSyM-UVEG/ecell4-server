# Spatiocyte con hilos de C++

Implementación prevista; todavía no está disponible ni se selecciona al compilar.
El motor disponible sigue siendo el Spatiocyte serial de `src/ecell4_base`.

El trabajo nuevo se desarrollará aquí, con `std::thread` y primitivas de la
biblioteca estándar. Sin MPI ni OpenMP. Mantener el código independiente de
FastAPI, HTTP, React y del empaquetador del servidor. Integrar mediante un
adaptador pequeño en Spatiocyte; conservar el serial como referencia.

Antes de activar paralelismo: definir propiedad de vóxeles y fronteras,
resolución de colisiones/reacciones, orden de eventos y asignación del RNG.
Paralelizar directamente el bucle de difusión actual provocaría carreras y
cambiaría la simulación. Medir equilibrio, difusión, cinética y distribución de
resultados además del tiempo. Los checkpoints deben identificar implementación
y versión; no prometer continuidad exacta entre implementaciones distintas.
