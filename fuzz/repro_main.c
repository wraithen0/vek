/* Runs libFuzzer artifacts through the harness without libFuzzer.
 * Built by `make fuzz/build/repro`, which links the same sanitized objects
 * as the soak and renames the harness entrypoint (see the Makefile), so a
 * crash found at hour 19 reproduces here with a plain sanitizer trace. */

#include <stdio.h>
#include <stdlib.h>

int vek_fuzz_target(const unsigned char *data, size_t size);
void vek_fuzz_report(void);

static unsigned char *read_whole(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    long size;
    unsigned char *buf;

    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) != 0 || (size = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    buf = malloc(size ? (size_t)size : 1);
    if (buf && fread(buf, 1, (size_t)size, f) != (size_t)size) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    if (buf)
        *len = (size_t)size;
    return buf;
}

int main(int argc, char **argv)
{
    int status = 0;

    for (int i = 1; i < argc; i++) {
        size_t len = 0;
        unsigned char *data = read_whole(argv[i], &len);

        if (!data) {
            fprintf(stderr, "repro: cannot read %s\n", argv[i]);
            status = 2;
            continue;
        }
        fprintf(stderr, "repro: %s (%zu bytes)\n", argv[i], len);
        vek_fuzz_target(data, len);
        free(data);
    }
    vek_fuzz_report();
    return status;
}
