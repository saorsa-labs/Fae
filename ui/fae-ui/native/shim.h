// C surface of fae-ui's AppKit shim, bound by `extern service Native` in src/native.blood.
// Main thread only unless noted. Slices arrive as (pointer, length).
#pragma once
#import <AppKit/AppKit.h>
#include <stddef.h>
#include <stdint.h>

// Exported by pkg/ui's mac host (host/abi.blood, mac/ui_abi.h). Declared, not included: the
// headers live in Blood's package cache.
extern uint64_t blood_ui_post_event(uint64_t host, uint64_t kind, uint64_t mods, int64_t a, int64_t b);
extern void *blood_mac_nswindow(uint64_t host);
// UI_EV_HOTKEY in ui_host_abi.h. The model tells its hotkeys apart by id.
enum { EV_HOTKEY = 11 };

static inline NSWindow *panel_of(uint64_t host) { return (__bridge NSWindow *)blood_mac_nswindow(host); }

uint64_t fae_ui_now_ns(void);

// ---- Start-up ----
// 0 usable; 1 no GUI session; 2 no Metal device.
uint32_t fae_ui_preflight(void);
// If fae_ui_startup_ok has not been called after `ms`, says so on stderr and exits with `code`.
void     fae_ui_startup_deadline(uint64_t ms, uint32_t code);
void     fae_ui_startup_ok(void);
// One instance per home folder, whatever TMPDIR says. FAE_UI_LOCK_DIR moves the lock file, for tests only.
// 1 locked, 0 another instance has it, 2 the lock file cannot be used, 3 FAE_UI_LOCK_DIR is not an absolute
// path. Held until the process ends.
uint32_t fae_ui_lock(void);

// ---- Panel ----
// Takes over the panel's Metal layer (see fae_ui_sync_presents) and keeps Cmd+H from hiding the panel
// without the model knowing. 0 if pkg/ui is not the version this was written for.
uint32_t fae_ui_panel_install(uint64_t host);
// Off while the panel is hidden, on from the message that reveals it.
void     fae_ui_sync_presents(uint32_t on);

// ---- Appearance ----
// Follows macOS between light and dark, without polling: each change posts hotkey event `event_id`.
// 0 if it cannot, and then it stays light.
uint32_t fae_ui_appearance_install(uint64_t host, uint32_t event_id);
// 1 if macOS is dark, as last heard.
uint32_t fae_ui_appearance_dark(void);
// Takes note of what macOS now is. 1 if that is a change.
uint32_t fae_ui_appearance_flips(uint32_t dark);
void     fae_ui_appearance_remove(void);

// ---- Glyph ----
// Left click posts hotkey event `click_id`; the menu posts `open_id` and `quit_id`.
uint32_t fae_ui_glyph_install(uint64_t host, uint32_t click_id, uint32_t open_id, uint32_t quit_id);
// 0 calm, 1 busy, 2 attention. `label` is the tooltip and the accessibility label.
uint32_t fae_ui_glyph_set(uint32_t state, const uint8_t *label, size_t n);
void     fae_ui_glyph_remove(void);

// ---- Quit ----
// Cmd+Q, SIGINT, SIGTERM and SIGHUP post `quit_id`. Logout and a quit Apple event stop fae and end the
// process at once, so they are never cancelled. 0 if pkg/ui's application delegate has changed.
uint32_t fae_ui_quit_install(uint64_t host, uint32_t quit_id);
// The signal that asked to quit, or 0.
int32_t  fae_ui_quit_signal(void);

// ---- The fae process ----
// Path of an executable `fae` beside this program. Returns its length, or 0 if there is none.
uint64_t fae_ui_fae_beside(uint8_t *path, size_t cap);
// `argv` is NUL-separated. Starts it in its own process group with pipes on all three standard streams.
// Returns 0, or an errno value.
int32_t  fae_ui_child_start(const uint8_t *argv, size_t n);
int32_t  fae_ui_child_pid(void);
// Descriptors to watch, -1 once closed. `which`: 0 stdout, 1 stderr.
int32_t  fae_ui_child_fd(uint32_t which);
// Bytes read; 0 at end of file, which also closes the descriptor; -1 when drained.
// What comes from stderr is also copied to this process's stderr.
int64_t  fae_ui_child_read(uint32_t which, uint8_t *buf, size_t n);
// Never blocks: what the pipe has no room for is written later, in order. 0 if fae's stdin is closed. Then
// it is killed, unless an approval is with it, and end of file on its stdout follows.
uint32_t fae_ui_child_write(const uint8_t *line, size_t n);
// An approval is with fae: killing it now could leave a send with an unknown outcome.
void     fae_ui_child_deciding(uint32_t on);
// Sends `stop`, closes stdin and waits up to `ms` for the process to end, then kills its group. A logout
// does the same, but leaves a fae that has an approval to finish by itself.
// Returns its wait status (see waitpid), or -1 if there was no child.
int32_t  fae_ui_child_stop(uint64_t ms);
void     fae_ui_error_text(int32_t code, uint8_t *buf, size_t cap);

// ---- Accessibility ----
// Names every dialog element that has no label of its own: View.describe_dialog takes none.
uint32_t fae_ui_ax_dialog_label(const uint8_t *label, size_t n);
// Makes every element's parent and window the ones AppKit lists it under. 1 if it is in place.
uint32_t fae_ui_ax_fix_parents(void);
// VoiceOver follows the active app, so while it runs a keyed panel also activates this app, and hiding
// the panel gives the front back. `force` acts as if VoiceOver were on.
void     fae_ui_vo_install(uint64_t host, uint32_t force);
// Call after every turn. With VoiceOver off it only gives back a front it had already taken.
void     fae_ui_vo_sync(void);
void     fae_ui_vo_remove(void);

// ---- Log ----
uint32_t fae_ui_log_open(const uint8_t *path, size_t n);
// Does nothing without an open log.
void     fae_ui_log_line(const uint8_t *line, size_t n);
