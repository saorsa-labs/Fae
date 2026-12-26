// What only the self-check needs. Linked into build/fae-ui-check; the linker leaves it out of fae-ui.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef void (*FaePostPass)(void *, void *, void *, void *, uint32_t, uint32_t, float);
extern void blood_mac_set_post_pass(uint64_t host, FaePostPass fn, void *ctx);

void     fae_ui_probe_install(uint64_t host);
// Frames handed to the GPU.
uint64_t fae_ui_probe_frames(void);
// Starts a sample and posts hotkey `event_id` from a background queue, once the main thread is asleep.
void     fae_ui_probe_trigger(uint64_t host, uint32_t event_id);
// [posted, first frame encoded, its GPU work done, panel became key], 0 where not seen.
void     fae_ui_probe_sample(uint64_t *out, size_t n);
int32_t  fae_ui_probe_front_pid(void);
int32_t  fae_ui_probe_menu_pid(void);
int32_t  fae_ui_probe_own_pid(void);
uint32_t fae_ui_probe_panel_key(uint64_t host);
uint32_t fae_ui_probe_panel_visible(uint64_t host);
uint32_t fae_ui_probe_refresh_hz(void);
uint64_t fae_ui_probe_user_idle_ms(void);
// [idle wake-ups, interrupt wake-ups, user + system CPU ns, physical footprint] of this process.
void     fae_ui_probe_usage(uint64_t *out, size_t n);
uint32_t fae_ui_probe_pid_alive(int32_t pid);
// SIGKILLs this process's own fae.
uint32_t fae_ui_probe_kill_child(void);

uint32_t fae_ui_probe_glyph_click(void);
// Runs a Glyph menu item by its title. 0 if there is no such item.
uint32_t fae_ui_probe_glyph_menu(const uint8_t *title, size_t n);
// The Glyph's accessibility label, and whether its picture differs from the one last asked about.
uint64_t fae_ui_probe_glyph_label(uint8_t *buf, size_t cap);
uint32_t fae_ui_probe_glyph_changed(void);
// From here on this process has a clipboard of its own, holding `text`: the user's is neither read nor
// changed. 1 if it worked.
uint32_t fae_ui_probe_clipboard(const uint8_t *text, size_t n);
// Takes Ctrl+Opt+Cmd+F first, so that fae-ui finds it in use. 1 if it was free.
uint32_t fae_ui_probe_take_hotkey(void);
// What NSApp shows from here on, in this process only: 0 whatever macOS does, 1 light, 2 dark, 3 another dark
// one. Takes effect 20 ms later, once the loop is asleep: a change wakes it, and one that comes earlier would
// not add a turn.
void     fae_ui_probe_set_appearance(uint32_t which);
// The setting of macOS itself, read without AppKit's appearances.
uint32_t fae_ui_probe_system_dark(void);
// Whether the panel itself is set to dark.
uint32_t fae_ui_probe_panel_dark(uint64_t host);
// What a logout does. Does not return.
void     fae_ui_probe_terminate(void);
// Queues Cmd and `key` (h, q or v), as the window server would.
void     fae_ui_probe_command_key(uint64_t host, uint8_t key);

// In-process NSAccessibility walk of the panel: one JSON object per line. Needs no AX permission.
uint64_t fae_ui_probe_ax_dump(uint64_t host, uint8_t *buf, size_t cap);
// Screen height in points of the top edge of the first text that starts with `text`; 0 if there is none.
int64_t  fae_ui_probe_ax_top(uint64_t host, const uint8_t *text, size_t n);
// 1 pressed, 0 refused, 2 not found.
uint32_t fae_ui_probe_ax_press(uint64_t host, const uint8_t *label, size_t n);
