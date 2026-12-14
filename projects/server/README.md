# Servidor de ejecución E-Cell4

Este proyecto adapta los modelos del editor a E-Cell4, expone la API HTTP,
administra resultados/checkpoints y empaqueta el ejecutable descargable.
El cálculo C++ y los ejecutores std::thread, CUDA y Metal pertenecen a `../engine`.
La interfaz React pertenece a `../web` y no se incluye en el ejecutable.

Para Spatiocyte, `GET /version` anuncia los ejecutores que incluye el proceso
en `spatiocyte_executors`. La disponibilidad de hardware se comprueba al crear
la simulación. `simulation.spatiocyte_executor` admite `auto`, `cpu`, `threads`,
`cuda`, `metal` y `native`. El editor solicita `auto`. Si se omite el parámetro
se conserva el comportamiento nativo de los clientes anteriores. El resultado
incluye `execution.runs` con el modo efectivo y los motivos de sustitución.
Para empaquetar el adaptador se requiere también el árbol `projects/engine`
y un compilador C++17. Véase [el informe](../../docs/resident-webmetal-20261213.md).

Los resultados de cada ejecución se guardan bajo
`results/nombremodelo-AAAA-MM-DD-HH-MM-SS/`, usando `modelFileName` del proyecto
y la hora local del equipo que ejecuta el motor. Las colisiones añaden `-2`,
`-3`, etc. Los directorios antiguos identificados por UUID siguen siendo válidos.
Véase `../../docs/storage.md` para las rutas persistentes y los temporales.

## Desarrollo independiente

Usar Python 3.11 y un entorno virtual dentro de `.build/`. Instalar primero el
wheel producido por el proyecto `engine`, junto con las dependencias fijadas:

```sh
python -m pip install /ruta/ecell4_base-2.1.2+lsym.2-PLATAFORMA.whl -r requirements.txt -c build-constraints.txt
python -B server.py --host 127.0.0.1 --port 62492
```

Desde la raíz del monorepositorio anteponer `projects/server/` a esas rutas.
No sustituir el wheel local por el original de PyPI: faltarían reproducibilidad
y checkpoints exactos. El fichero de configuración personal `ecell-storage.json`
no forma parte de las distribuciones.

## Empaquetar sin recompilar el motor C++

```sh
python -B build.py --engine-wheel /ruta/ecell4_base-2.1.2+lsym.2-PLATAFORMA.whl --build-dir .build/server
```

Ejecutarlo en un entorno de compilación dedicado: instala dependencias en ese
Python, construye el cargador de PyInstaller y prueba el ejecutable por HTTP.
Necesita un compilador C para el cargador. El resultado está en
`.build/server/dist/`, con `server-build.json` y el hash del wheel consumido.
No necesita Node, React ni los fuentes del motor. El wheel debe corresponder al
SO, arquitectura y Python del empaquetado. Las rutas de `--build-dir` pertenecen
a `.build/` de la raíz del proyecto (o del monorepositorio si está integrado).

Los scripts `build_windows_exe.bat`, `build_linux_exe.sh` y
`build_macos_exe.sh` de la raíz siguen ofreciendo la construcción completa.
El ejecutable conserva su nombre histórico `E-Cell4-Engine`: contiene servidor
y biblioteca de simulación, no la web. Cambiar solo el motor requiere volver a
empaquetarlo para distribuir ese nuevo motor; no exige cambiar la API HTTP.
