#ifndef DICTATION_WAYLAND_H
#define DICTATION_WAYLAND_H

struct desktop {
    struct wl_display *display;
    struct wl_seat *seat;
    struct zwp_virtual_keyboard_manager_v1 *manager;
    struct typing_map *map;
};

int desktop_connect(struct desktop *d);
void desktop_close(struct desktop *d);
int desktop_type(struct desktop *d, const char *text);

#endif
