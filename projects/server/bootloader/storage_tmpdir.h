/* E-Cell startup storage policy, applied before the one-file archive is extracted.
 * Uses PyInstaller's existing path and UTF-8 helpers on every platform. */
static int
ecell_storage_tmpdir(struct PYI_CONTEXT *ctx)
{
    static char temporary[PYI_PATH_MAX];
    char root[PYI_PATH_MAX], candidate[PYI_PATH_MAX], parent[PYI_PATH_MAX];
    char probe[PYI_PATH_MAX], other[PYI_PATH_MAX];
    char *configured = pyi_getenv("ECELL_WORKSPACE");
    if (configured && configured[0]) {
#ifdef _WIN32
        int absolute = (strlen(configured) > 2 && configured[1] == ':' &&
                        (configured[2] == '\\' || configured[2] == '/')) ||
                       (configured[0] == '\\' && configured[1] == '\\');
#else
        int absolute = configured[0] == '/';
#endif
        if (!absolute || strlen(configured) >= PYI_PATH_MAX) {
            free(configured);
            PYI_ERROR("ECELL_WORKSPACE must be an absolute directory.\n");
            return -1;
        }
        strcpy(root, configured);
    } else {
        if (!pyi_path_dirname(root, ctx->executable_filename)) {
            free(configured);
            return -1;
        }
        strcpy(candidate, root);
        for (;;) {
            if (!pyi_path_join(probe, candidate, "ecell-storage.json") ||
                !pyi_path_join(other, candidate, "package.json")) {
                free(configured);
                return -1;
            }
            if (pyi_path_exists(probe) ||
                (pyi_path_exists(other) && (
                    (pyi_path_join(probe, candidate, "backend") && pyi_path_exists(probe)) ||
                    (pyi_path_join(probe, candidate, "projects/server") && pyi_path_exists(probe))))) {
                strcpy(root, candidate);
                break;
            }
            if (!pyi_path_dirname(parent, candidate) || !strcmp(parent, candidate) || !parent[0]) break;
            strcpy(candidate, parent);
        }
    }
    free(configured);
    if (!pyi_path_join(candidate, root, ".build") ||
        !pyi_path_join(temporary, candidate, "tmp")) return -1;
    ctx->runtime_tmpdir = temporary;
    /* Children and the Python runtime use exactly the same resolved workspace. */
    if (pyi_setenv("ECELL_WORKSPACE", root) || pyi_setenv("TEMP", temporary) ||
        pyi_setenv("TMP", temporary) || pyi_setenv("TMPDIR", temporary)) return -1;
    return 0;
}
