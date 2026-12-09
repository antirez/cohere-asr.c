/* Exercise successive decoder fragments on one Wayland connection. */
#include "dictation_wayland.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    struct desktop d = {0};
    char *text = NULL;
    size_t capacity = 0;
    int ok = desktop_connect(&d);
    if (ok) {
        puts("Ready");
        fflush(stdout);
    }
    while (ok && getdelim(&text, &capacity, 0, stdin) >= 0)
        ok = desktop_type(&d, text);
    free(text);
    desktop_close(&d);
    return !ok || ferror(stdin);
}
