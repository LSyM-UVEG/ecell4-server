# Mantener Spatiocyte al actualizar E-Cell4

La copia editable es `src/ecell4_base/`, versionada en SVN. Incluye core y
bindings, además de Spatiocyte: este solver no es un proyecto independiente
del resto de la biblioteca. El servidor HTTP y la web están fuera del árbol.

`upstream.lock.json` registra el ancestro original sin modificaciones, su URL
y SHA-256. La reorganización conserva **ecell4_base 2.1.2**, con 16 archivos
localmente distintos: orden estable de especies, acceso a checkpoints y sus
bindings. No actualiza silenciosamente la física a la punta de GitHub.
`greens_functions` se fija separadamente; no sigue una rama móvil.

## Preparar una actualización

1. Elegir un commit completo o una distribución oficial de
   https://github.com/ecell/ecell4_base. Revisar cambios, dependencias y licencia.
   Para GitHub, usar `https://codeload.github.com/ecell/ecell4_base/tar.gz/COMMIT`.
   Descargar el archivo en `.build/`, calcular su SHA-256 y conservar ese valor;
   un hash calculado identifica los bytes, no acredita por sí solo su origen.
2. Desde este directorio, ejecutar (sustituir los valores de ejemplo):

   ```sh
   python -B upstream.py prepare .build/update-REF --url URL_INMUTABLE --sha256 SHA256 --reference COMMIT_O_VERSION
   ```

   Dentro del monorepositorio, ejecutar desde su raíz con
   `python -B projects/engine/upstream.py ...`; `.build/` será la de la raíz.
   Se recuperan el ancestro y el nuevo upstream, se verifica cada SHA-256 y se
   fusionan **ancestro + cambios locales + cambios upstream** con `git merge-file`.
   Git es una herramienta de fusión, no el control de versiones del proyecto.
   No se escribe en la copia mantenida en esta fase.
3. Revisar `review.json` y `candidate/`. Los conflictos de contenido tienen
   marcadores LOCAL/BASE/UPSTREAM. Altas coincidentes, borrados frente a cambios
   y binarios también requieren revisión explícita. Los tres árboles originales
   quedan disponibles en `ancestor/`, `local/` y `upstream/`.
4. Resolver cada conflicto en `candidate/` y registrarlo:

   ```sh
   python -B upstream.py resolve .build/update-REF ecell4/spatiocyte/ARCHIVO.cpp
   ```

   Para aceptar un borrado, borrar ese archivo únicamente de `candidate/` antes
   de marcarlo resuelto. `resolve` rechaza marcadores pendientes. La decisión
   semántica y física requiere revisión humana aunque Git no detecte conflictos.
5. Aplicar el candidato revisado:

   ```sh
   python -B upstream.py apply .build/update-REF
   ```

   Bloquea conflictos, marcadores y cambios locales posteriores a la preparación.
   Conserva `before-apply/` y actualiza fuente y lock conjuntamente; restaura ambos
   si falla la escritura. No ejecuta commits ni publicaciones automáticamente.

## Validar y registrar en SVN

Actualizar explícitamente `VERSION` en `build.py` cuando cambia el motor.
Revisar el SHA y versión de `greens_functions` si el nuevo upstream cambia ese
submódulo; no sustituirlo automáticamente por el último. Si se pasa del sdist de
PyPI a un archivo GitHub, revisar también las diferencias de empaquetado.

Ejecutar pruebas del gestor, compilar el wheel en Windows/Linux desde el mismo
árbol, comparar `source_files_sha256` de sus `provenance.json` y probar
reproducibilidad, difusión/reacción y checkpoints con el servidor empaquetado.
Una fusión textual limpia no demuestra equivalencia científica. Los checkpoints
exactos antiguos necesitan el ejecutable original conservado.

En la raíz del monorepositorio: añadir los nuevos archivos con `svn add`, marcar
los borrados con `svn delete` tras revisar `svn status`, generar el diff contra
BASE en `chatgpt_diffs/` y registrar fuente, lock, pruebas y documentación en
un mismo commit `Chatgpt:`. No versionar `.build/`, dependencias ni ZIP generados.
Guardar el resumen de validación en `docs/`. Revertir una actualización desde
una copia limpia con `svn merge -c -REVISION .` y registrar la fusión inversa.

Los backends propios deben crecer fuera de `src/ecell4_base`, manteniendo un
adaptador pequeño hacia upstream. Esto reduce los conflictos futuros, pero no
elimina la necesidad de revisar cambios en core, calendario, RNG y bindings.
