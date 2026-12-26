#import <AppKit/AppKit.h>
#import <Carbon/Carbon.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <libproc.h>
#include <mach/mach_time.h>
#import <objc/runtime.h>
#include <signal.h>
#include <stdatomic.h>
#include <unistd.h>
#include "probe.h"
#include "shim.h"

enum { S_POSTED, S_ENCODED, S_GPU, S_KEY, S_COUNT };
static _Atomic uint64_t g_sample[S_COUNT];
static _Atomic uint64_t g_frames;
static id g_key_observer;

static void mark_once(int slot) {
    if (atomic_load(&g_sample[S_POSTED]) == 0) return;
    uint64_t none = 0;
    atomic_compare_exchange_strong(&g_sample[slot], &none, fae_ui_now_ns());
}

static void on_post_pass(void *ctx, void *device, void *cb, void *tex, uint32_t w, uint32_t h, float scale) {
    (void)ctx; (void)device; (void)tex; (void)w; (void)h; (void)scale;
    atomic_fetch_add(&g_frames, 1);
    if (atomic_load(&g_sample[S_POSTED]) == 0 || atomic_load(&g_sample[S_ENCODED]) != 0) return;
    mark_once(S_ENCODED);
    [(__bridge id<MTLCommandBuffer>)cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusCompleted) mark_once(S_GPU);
    }];
}

void fae_ui_probe_install(uint64_t host) {
    NSWindow *window = panel_of(host);
    if (!window || g_key_observer) return;
    g_key_observer = [NSNotificationCenter.defaultCenter
        addObserverForName:NSWindowDidBecomeKeyNotification object:window queue:nil
                usingBlock:^(NSNotification *note) { (void)note; mark_once(S_KEY); }];
    blood_mac_set_post_pass(host, on_post_pass, NULL);
}

uint64_t fae_ui_probe_frames(void) { return atomic_load(&g_frames); }

void fae_ui_probe_trigger(uint64_t host, uint32_t event_id) {
    for (int i = 0; i < S_COUNT; i++) atomic_store(&g_sample[i], 0);
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_MSEC),
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
        atomic_store(&g_sample[S_POSTED], fae_ui_now_ns());
        blood_ui_post_event(host, EV_HOTKEY, 0, (int64_t)event_id, 0);
    });
}

void fae_ui_probe_sample(uint64_t *out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = i < S_COUNT ? atomic_load(&g_sample[i]) : 0;
}

int32_t fae_ui_probe_front_pid(void) {
    @autoreleasepool { return NSWorkspace.sharedWorkspace.frontmostApplication.processIdentifier; }
}

int32_t fae_ui_probe_menu_pid(void) {
    @autoreleasepool { return NSWorkspace.sharedWorkspace.menuBarOwningApplication.processIdentifier; }
}

int32_t fae_ui_probe_own_pid(void) { return getpid(); }

uint32_t fae_ui_probe_panel_key(uint64_t host) { return panel_of(host).isKeyWindow ? 1 : 0; }

uint32_t fae_ui_probe_panel_visible(uint64_t host) { return panel_of(host).isVisible ? 1 : 0; }

uint32_t fae_ui_probe_refresh_hz(void) {
    NSInteger hz = NSScreen.mainScreen.maximumFramesPerSecond;
    return hz > 0 ? (uint32_t)hz : 60;
}

uint64_t fae_ui_probe_user_idle_ms(void) {
    CFTimeInterval s = CGEventSourceSecondsSinceLastEventType(kCGEventSourceStateHIDSystemState, kCGAnyInputEventType);
    return s > 0 ? (uint64_t)(s * 1000.0) : 0;
}

void fae_ui_probe_usage(uint64_t *out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = 0;
    struct rusage_info_v4 ru;
    if (n < 4 || proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&ru) != 0) return;
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    out[0] = ru.ri_pkg_idle_wkups;
    out[1] = ru.ri_interrupt_wkups;
    out[2] = (ru.ri_user_time + ru.ri_system_time) * tb.numer / tb.denom;
    out[3] = ru.ri_phys_footprint;
}

uint32_t fae_ui_probe_pid_alive(int32_t pid) { return pid > 0 && (kill(pid, 0) == 0 || errno == EPERM); }

uint32_t fae_ui_probe_kill_child(void) {
    int32_t pid = fae_ui_child_pid();
    return pid > 0 && kill(pid, SIGKILL) == 0;
}

// ---- Glyph -------------------------------------------------------------------------------------

static NSStatusBarButton *button_in(NSView *view) {
    if ([view isKindOfClass:NSStatusBarButton.class]) return (NSStatusBarButton *)view;
    for (NSView *child in view.subviews) {
        NSStatusBarButton *found = button_in(child);
        if (found) return found;
    }
    return nil;
}

static NSStatusBarButton *glyph_button(void) {
    for (NSWindow *window in NSApp.windows) {
        NSStatusBarButton *found = button_in(window.contentView);
        if (found) return found;
    }
    return nil;
}

uint32_t fae_ui_probe_glyph_click(void) {
    NSStatusBarButton *button = glyph_button();
    [button performClick:nil];
    return button ? 1 : 0;
}

uint32_t fae_ui_probe_glyph_menu(const uint8_t *title, size_t n) {
    NSString *want = [[NSString alloc] initWithBytes:title length:n encoding:NSUTF8StringEncoding];
    NSMenu *menu = [glyph_button().target valueForKey:@"menu"];
    NSInteger at = menu ? [menu indexOfItemWithTitle:want] : -1;
    if (at < 0) return 0;
    [menu performActionForItemAtIndex:at];
    return 1;
}

uint64_t fae_ui_probe_glyph_label(uint8_t *buf, size_t cap) {
    const char *text = glyph_button().accessibilityLabel.UTF8String;
    return text ? strlcpy((char *)buf, text, cap) : 0;
}

uint32_t fae_ui_probe_glyph_changed(void) {
    static NSData *last;
    NSData *now = glyph_button().image.TIFFRepresentation;
    bool changed = now && ![now isEqualToData:last];
    last = now;
    return changed ? 1 : 0;
}

static NSPasteboard *g_clipboard;

static NSPasteboard *own_clipboard(id self, SEL sel) {
    (void)self; (void)sel;
    return g_clipboard;
}

static void release_clipboard(void) { [g_clipboard releaseGlobally]; }

uint32_t fae_ui_probe_clipboard(const uint8_t *text, size_t n) {
    @autoreleasepool {
        if (!g_clipboard) {
            Method general = class_getClassMethod(NSPasteboard.class, @selector(generalPasteboard));
            g_clipboard = [NSPasteboard pasteboardWithUniqueName];
            if (!general || !g_clipboard) return 0;
            atexit(release_clipboard);
            method_setImplementation(general, (IMP)own_clipboard);
        }
        NSString *string = [[NSString alloc] initWithBytes:text length:n encoding:NSUTF8StringEncoding];
        [g_clipboard clearContents];
        return NSPasteboard.generalPasteboard == g_clipboard && [g_clipboard setString:string forType:NSPasteboardTypeString];
    }
}

uint32_t fae_ui_probe_take_hotkey(void) {
    EventHotKeyRef ref = NULL;
    EventHotKeyID name = {.signature = 'prob', .id = 1};
    return RegisterEventHotKey(kVK_ANSI_F, cmdKey | optionKey | controlKey, name, GetApplicationEventTarget(),
                               kEventHotKeyExclusive, &ref) == noErr;
}

void fae_ui_probe_set_appearance(uint32_t which) {
    NSAppearanceName names[] = {nil, NSAppearanceNameAqua, NSAppearanceNameDarkAqua, NSAppearanceNameVibrantDark};
    NSAppearanceName name = which < sizeof names / sizeof *names ? names[which] : nil;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
        NSApp.appearance = name ? [NSAppearance appearanceNamed:name] : nil;
    });
}

uint32_t fae_ui_probe_system_dark(void) {
    return [[NSUserDefaults.standardUserDefaults stringForKey:@"AppleInterfaceStyle"] isEqualToString:@"Dark"];
}

uint32_t fae_ui_probe_panel_dark(uint64_t host) {
    return [panel_of(host).appearance.name isEqualToString:NSAppearanceNameDarkAqua];
}

void fae_ui_probe_terminate(void) { [NSApp terminate:nil]; }

void fae_ui_probe_command_key(uint64_t host, uint8_t key) {
    NSString *text = [NSString stringWithFormat:@"%c", key];
    unsigned short code = kVK_ANSI_H;
    if (key == 'q') code = kVK_ANSI_Q;
    else if (key == 'v') code = kVK_ANSI_V;
    NSEvent *event = [NSEvent keyEventWithType:NSEventTypeKeyDown location:NSZeroPoint
                                 modifierFlags:NSEventModifierFlagCommand
                                     timestamp:NSProcessInfo.processInfo.systemUptime
                                  windowNumber:panel_of(host).windowNumber context:nil
                                    characters:text charactersIgnoringModifiers:text isARepeat:NO
                                       keyCode:code];
    [NSApp postEvent:event atStart:NO];
}

// ---- Accessibility -----------------------------------------------------------------------------

static void ax_walk(id node, int depth, void (^visit)(id node, int depth)) {
    if (depth > 12) return;
    visit(node, depth);
    if (![node respondsToSelector:@selector(accessibilityChildren)]) return;
    for (id child in [node accessibilityChildren]) ax_walk(child, depth + 1, visit);
}

static NSString *ax_label(id node) {
    NSString *label = [node respondsToSelector:@selector(accessibilityLabel)] ? [node accessibilityLabel] : nil;
    if (label.length) return label;
    return [node respondsToSelector:@selector(accessibilityTitle)] ? [node accessibilityTitle] : nil;
}

uint64_t fae_ui_probe_ax_dump(uint64_t host, uint8_t *buf, size_t cap) {
    __block size_t used = 0;
    @autoreleasepool {
        NSWindow *window = panel_of(host);
        if (!window) return 0;
        ax_walk(window, 0, ^(id node, int depth) {
            NSMutableDictionary *row = [@{@"event": @"ax", @"depth": @(depth)} mutableCopy];
            if ([node respondsToSelector:@selector(accessibilityRole)]) row[@"role"] = [node accessibilityRole];
            if ([node respondsToSelector:@selector(accessibilitySubrole)]) row[@"subrole"] = [node accessibilitySubrole];
            row[@"label"] = ax_label(node);
            if ([node respondsToSelector:@selector(accessibilityValue)]) row[@"value"] = [[node accessibilityValue] description];
            if ([node respondsToSelector:@selector(isAccessibilityEnabled)]) row[@"enabled"] = @([node isAccessibilityEnabled]);
            if ([node respondsToSelector:@selector(isAccessibilityFocused)]) row[@"focused"] = @([node isAccessibilityFocused]);
            if ([node isKindOfClass:NSClassFromString(@"UiA11yElement")]) {
                id parent = [node accessibilityParent];
                row[@"parent"] = [parent accessibilityRole] ?: @"none";
                row[@"in_window"] = @([node accessibilityWindow] == window);
            }
            NSData *json = [NSJSONSerialization dataWithJSONObject:row options:NSJSONWritingSortedKeys error:nil];
            if (!json || used + json.length + 1 > cap) return;
            memcpy(buf + used, json.bytes, json.length);
            used += json.length;
            buf[used++] = '\n';
        });
    }
    return used;
}

uint32_t fae_ui_probe_ax_press(uint64_t host, const uint8_t *label, size_t n) {
    __block uint32_t result = 2;
    @autoreleasepool {
        NSWindow *window = panel_of(host);
        NSString *want = [[NSString alloc] initWithBytes:label length:n encoding:NSUTF8StringEncoding];
        if (!window || !want) return 2;
        ax_walk(window, 0, ^(id node, int depth) {
            (void)depth;
            if (result != 2 || ![ax_label(node) isEqualToString:want]) return;
            if (![node respondsToSelector:@selector(accessibilityRole)]) return;
            if (![[node accessibilityRole] isEqualToString:NSAccessibilityButtonRole]) return;
            result = [node accessibilityPerformPress] ? 1 : 0;
        });
    }
    return result;
}

int64_t fae_ui_probe_ax_top(uint64_t host, const uint8_t *text, size_t n) {
    __block int64_t top = 0;
    @autoreleasepool {
        NSString *want = [[NSString alloc] initWithBytes:text length:n encoding:NSUTF8StringEncoding];
        ax_walk(panel_of(host), 0, ^(id node, int depth) {
            (void)depth;
            if (top || ![node respondsToSelector:@selector(accessibilityRole)]) return;
            if (![[node accessibilityRole] isEqualToString:NSAccessibilityStaticTextRole]) return;
            NSString *value = [[node accessibilityValue] description];
            if ([value hasPrefix:want] || [ax_label(node) hasPrefix:want]) top = (int64_t)NSMaxY([node accessibilityFrame]);
        });
    }
    return top;
}
