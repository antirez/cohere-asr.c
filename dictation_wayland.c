#define _GNU_SOURCE
#include "dictation_wayland.h"
#include "build/virtual-keyboard-client.h"
#include <linux/input-event-codes.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <uchar.h>
#include <unistd.h>
#include <xkbcommon/xkbcommon.h>

static void desktop_global(void *userdata, struct wl_registry *registry, uint32_t name,
                           const char *interface, uint32_t version) {
    (void)version;
    struct desktop *d = userdata;
    if (!d->seat && !strcmp(interface, wl_seat_interface.name))
        d->seat = wl_registry_bind(registry, name, &wl_seat_interface, 1);
    if (!d->manager && !strcmp(interface, zwp_virtual_keyboard_manager_v1_interface.name))
        d->manager = wl_registry_bind(registry, name, &zwp_virtual_keyboard_manager_v1_interface, 1);
}

static void desktop_global_remove(void *userdata, struct wl_registry *registry, uint32_t name) {
    (void)userdata;
    (void)registry;
    (void)name;
}

/* Use the physical codes of printable keys in the generated layout. */
static const uint8_t text_keys[] = {
    KEY_1, KEY_2, KEY_3, KEY_4, KEY_5, KEY_6, KEY_7, KEY_8, KEY_9, KEY_0, KEY_MINUS, KEY_EQUAL,
    KEY_Q, KEY_W, KEY_E, KEY_R, KEY_T, KEY_Y, KEY_U, KEY_I, KEY_O, KEY_P, KEY_LEFTBRACE, KEY_RIGHTBRACE,
    KEY_A, KEY_S, KEY_D, KEY_F, KEY_G, KEY_H, KEY_J, KEY_K, KEY_L, KEY_SEMICOLON, KEY_APOSTROPHE,
    KEY_Z, KEY_X, KEY_C, KEY_V, KEY_B, KEY_N, KEY_M, KEY_COMMA, KEY_DOT, KEY_SLASH, KEY_SPACE,
    KEY_GRAVE, KEY_BACKSLASH, KEY_102ND,
};
enum { KEYMAP_BATCH = sizeof(text_keys) / sizeof(*text_keys) };

struct typing_map {
    struct zwp_virtual_keyboard_v1 *keyboard;
    locale_t utf8;
    xkb_keysym_t symbols[KEYMAP_BATCH];
    size_t count;
};

static int set_keymap(struct desktop *d, const xkb_keysym_t *symbols, size_t unique) {
    struct typing_map *map_state = d->map;
    if (map_state->keyboard && unique == map_state->count &&
        !memcmp(symbols, map_state->symbols, unique * sizeof(*symbols)))
        return 1;

    int fd = memfd_create("cohere-keymap", MFD_CLOEXEC);
    if (fd < 0) return 0;
    FILE *map = fdopen(fd, "w");
    if (!map) {
        close(fd);
        return 0;
    }

    fputs("xkb_keymap { xkb_keycodes { minimum = 8; maximum = 255;\n", map);
    for (size_t i = 0; i < unique; i++)
        fprintf(map, "<K%03zu> = %d;\n", i, text_keys[i] + 8);
    fputs("}; xkb_types { type \"ONE_LEVEL\" { modifiers = None; }; };\n"
          "xkb_compatibility {}; xkb_symbols {\n", map);
    for (size_t i = 0; i < unique; i++) {
        char name[64];
        int length = xkb_keysym_get_name(symbols[i], name, sizeof(name));
        if (length <= 0 || (size_t)length >= sizeof(name)) {
            fclose(map);
            return 0;
        }
        fprintf(map, "key <K%03zu> { [ %s ] };\n", i, name);
    }
    fputs("}; };\n", map);
    fputc(0, map);
    long length = ftell(map);
    if (ferror(map) || length < 0 || fflush(map) == EOF) {
        fclose(map);
        return 0;
    }
    /* A keyboard keeps its original map for all of its key events. */
    struct zwp_virtual_keyboard_v1 *keyboard =
        zwp_virtual_keyboard_manager_v1_create_virtual_keyboard(d->manager, d->seat);
    if (!keyboard) {
        fclose(map);
        return 0;
    }
    zwp_virtual_keyboard_v1_keymap(keyboard, WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1, fd, (uint32_t)length);
    fclose(map);
    zwp_virtual_keyboard_v1_modifiers(keyboard, 0, 0, 0, 0);
    if (wl_display_roundtrip(d->display) < 0) {
        zwp_virtual_keyboard_v1_destroy(keyboard);
        return 0;
    }
    /* Keep a keyboard on the seat while replacing an immutable keymap. */
    if (map_state->keyboard) zwp_virtual_keyboard_v1_destroy(map_state->keyboard);
    map_state->keyboard = keyboard;
    map_state->count = unique;
    memcpy(map_state->symbols, symbols, unique * sizeof(*symbols));
    return 1;
}

int desktop_connect(struct desktop *d) {
    static const struct wl_registry_listener listener = {desktop_global, desktop_global_remove};
    d->display = wl_display_connect(NULL);
    if (!d->display) {
        fprintf(stderr, "Cannot connect to Wayland. Run dictation in a Wayland session.\n");
        return 0;
    }
    struct wl_registry *registry = wl_display_get_registry(d->display);
    if (!registry) return 0;
    wl_registry_add_listener(registry, &listener, d);
    int result = wl_display_roundtrip(d->display);
    wl_registry_destroy(registry);
    if (result < 0 || !d->seat || !d->manager) {
        fputs("The Wayland session needs a seat and the virtual keyboard protocol.\n", stderr);
        return 0;
    }
    d->map = calloc(1, sizeof(*d->map));
    if (!d->map) {
        perror("Cannot allocate Wayland keymap");
        return 0;
    }
    d->map->utf8 = newlocale(LC_CTYPE_MASK, "C.UTF-8", NULL);
    if (!d->map->utf8) d->map->utf8 = newlocale(LC_CTYPE_MASK, "en_US.UTF-8", NULL);
    if (!d->map->utf8) {
        perror("Cannot select a UTF-8 locale");
        return 0;
    }
    /* Announce the keyboard before recording, so a keyboardless seat has
     * time to notify its clients before the first decoded text arrives. */
    const xkb_keysym_t space = XKB_KEY_space;
    if (set_keymap(d, &space, 1)) return 1;
    fputs("Cannot initialize the Wayland virtual keyboard.\n", stderr);
    return 0;
}

static int send_keys(struct desktop *d, const xkb_keysym_t *symbols, size_t unique,
                     const uint8_t *keys, size_t count) {
    if (!set_keymap(d, symbols, unique)) return 0;
    struct zwp_virtual_keyboard_v1 *keyboard = d->map->keyboard;
    struct timespec now = {0};
    clock_gettime(CLOCK_MONOTONIC, &now);
    uint32_t time = (uint32_t)((uint64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000);
    for (size_t i = 0; i < count; i++) {
        zwp_virtual_keyboard_v1_key(keyboard, time, keys[i], WL_KEYBOARD_KEY_STATE_PRESSED);
        zwp_virtual_keyboard_v1_key(keyboard, time, keys[i], WL_KEYBOARD_KEY_STATE_RELEASED);
    }
    return wl_display_roundtrip(d->display) >= 0;
}

static int type_text(struct desktop *d, const char *text) {
    size_t left = strlen(text);
    if (!left) return 1;
    uint8_t keys[256];
    xkb_keysym_t symbols[KEYMAP_BATCH];
    size_t unique = d->map->count, count = 0;
    memcpy(symbols, d->map->symbols, unique * sizeof(*symbols));
    locale_t previous = uselocale(d->map->utf8);
    int ok = 1;
    mbstate_t state = {0};
    while (ok && left) {
        char32_t ch;
        size_t n = mbrtoc32(&ch, text, left, &state);
        if (n == 0 || n > left) {
            ok = 0;
            break;
        }
        text += n;
        left -= n;
        /* Text separators must not turn into Enter or Tab key presses. */
        if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
        if (ch < ' ' || (ch >= 0x7f && ch <= 0x9f)) continue;
        xkb_keysym_t symbol = xkb_utf32_to_keysym(ch);
        if (symbol == XKB_KEY_NoSymbol) continue;
        size_t slot = 0;
        while (slot < unique && symbols[slot] != symbol) slot++;
        if (slot == KEYMAP_BATCH) {
            if (count && !send_keys(d, symbols, unique, keys, count)) {
                ok = 0;
                break;
            }
            slot = count = unique = 0;
        }
        if (slot == unique) symbols[unique++] = symbol;
        keys[count++] = text_keys[slot];
        if (count == sizeof(keys)) {
            ok = send_keys(d, symbols, unique, keys, count);
            count = 0;
        }
    }
    if (ok && count) ok = send_keys(d, symbols, unique, keys, count);
    uselocale(previous);
    return ok;
}

int desktop_type(struct desktop *d, const char *text) {
    if (type_text(d, text)) return 1;
    fputs("Could not type the complete transcription into the Wayland window.\n", stderr);
    return 0;
}

void desktop_close(struct desktop *d) {
    if (d->map) {
        if (d->map->keyboard) zwp_virtual_keyboard_v1_destroy(d->map->keyboard);
        if (d->map->utf8) freelocale(d->map->utf8);
        free(d->map);
    }
    if (d->manager) zwp_virtual_keyboard_manager_v1_destroy(d->manager);
    if (d->seat) wl_seat_destroy(d->seat);
    if (d->display) wl_display_disconnect(d->display);
}
