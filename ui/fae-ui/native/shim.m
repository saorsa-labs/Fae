#if !__has_feature(objc_arc)
#error "shim.m needs -fobjc-arc"
#endif
#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <Security/AuthSession.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#import <objc/runtime.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "shim.h"

extern char **environ;

static void post_hotkey(uint64_t host, uint32_t event_id) {
    blood_ui_post_event(host, EV_HOTKEY, 0, (int64_t)event_id, 0);
}

static NSString *text_from(const uint8_t *text, size_t n) {
    return [[NSString alloc] initWithBytes:text length:n encoding:NSUTF8StringEncoding];
}

// The mach timebase pkg/ui stamps its events with.
uint64_t fae_ui_now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// ---- Start-up ----------------------------------------------------------------------------------

uint32_t fae_ui_preflight(void) {
    @autoreleasepool {
        SecuritySessionId session = 0;
        SessionAttributeBits bits = 0;
        if (SessionGetInfo(callerSecuritySession, &session, &bits) != errSessionSuccess) return 1;
        if (!(bits & sessionHasGraphicAccess)) return 1;
        CFDictionaryRef info = CGSessionCopyCurrentDictionary();
        if (!info) return 1;
        CFRelease(info);
        return MTLCreateSystemDefaultDevice() ? 0 : 2;
    }
}

static _Atomic bool g_started;

void fae_ui_startup_ok(void) { atomic_store(&g_started, true); }

void fae_ui_startup_deadline(uint64_t ms, uint32_t code) {
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(ms * NSEC_PER_MSEC)),
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        if (atomic_load(&g_started)) return;
        static const char text[] = "fae-ui: the panel did not open in time. Use the terminal surface instead: run `fae`.\n";
        (void)!write(STDERR_FILENO, text, sizeof text - 1);
        _exit((int)code);
    });
}

// Whatever is opened next takes a closed standard descriptor's number, and would then receive what is
// written to stderr. Runs before `main`, so before anything here opens a file.
__attribute__((constructor)) static void fill_standard_fds(void) {
    for (int fd = STDIN_FILENO; fd <= STDERR_FILENO; fd++) {
        if (fcntl(fd, F_GETFD) < 0 && errno == EBADF) (void)open("/dev/null", O_RDWR);
    }
}

uint32_t fae_ui_lock(void) {
    char path[PATH_MAX];
    int len;
    const char *dir = getenv("FAE_UI_LOCK_DIR");
    if (dir) {
        if (dir[0] != '/') return 3;
        len = snprintf(path, sizeof path, "%s/fae-ui.lock", dir);
    } else {
        // Not a temporary folder: macOS removes what has not been used there for three days, and TMPDIR can
        // differ between two starts. Beside fae's own folder and not in it, because creating and checking
        // that one is up to fae.
        const char *home = getenv("HOME");
        if (!home || home[0] != '/') return 2;
        // Only a new account lacks these. If they cannot be made, `open` fails.
        static const char *const parents[] = {"Library", "Library/Application Support"};
        for (size_t i = 0; i < sizeof parents / sizeof *parents; i++) {
            len = snprintf(path, sizeof path, "%s/%s", home, parents[i]);
            if (len < 0 || (size_t)len >= sizeof path) return 2;
            (void)mkdir(path, 0700);
        }
        len = snprintf(path, sizeof path, "%s/Library/Application Support/saorsa-fae.lock", home);
    }
    if (len < 0 || (size_t)len >= sizeof path) return 2;
    // Without blocking, in case something else than a file is there.
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
    if (fd < 0) return 2;
    if (flock(fd, LOCK_EX | LOCK_NB) == 0) return 1;  // The kernel drops it with the process.
    uint32_t why = errno == EWOULDBLOCK ? 0 : 2;
    close(fd);
    return why;
}

// ---- Panel -------------------------------------------------------------------------------------

// pkg/ui presents every frame of a hidden window with presentsWithTransaction (`pre_show_sync` in
// shell_mac.m), although only the frame that is about to be revealed needs it. An ordered-out window
// holds such drawables for about 200 ms, so the frames drawn on dismissal used up the layer's three
// and the next summon blocked the main thread in nextDrawable. Presented without a transaction, a
// hidden frame gives its drawable back within a refresh or two.
static bool g_sync_presents = true;

@interface FaePanelLayer : CAMetalLayer
@end

@implementation FaePanelLayer
- (void)setPresentsWithTransaction:(BOOL)on { super.presentsWithTransaction = on && g_sync_presents; }
@end

static CAMetalLayer *metal_layer_in(NSView *view) {
    if ([view.layer isKindOfClass:CAMetalLayer.class]) return (CAMetalLayer *)view.layer;
    for (NSView *child in view.subviews) {
        CAMetalLayer *found = metal_layer_in(child);
        if (found) return found;
    }
    return nil;
}

uint32_t fae_ui_panel_install(uint64_t host) {
    NSWindow *window = panel_of(host);
    window.canHide = NO;
    CAMetalLayer *layer = metal_layer_in(window.contentView);
    // The subclass adds no storage, so an existing plain layer can become one.
    if (!layer || object_getClass(layer) != CAMetalLayer.class) return 0;
    object_setClass(layer, FaePanelLayer.class);
    return 1;
}

void fae_ui_sync_presents(uint32_t on) { g_sync_presents = on != 0; }

// ---- Appearance --------------------------------------------------------------------------------

// Watches the app and not the panel: pkg/ui gives its window a fixed appearance.
@interface FaeAppearance : NSObject
@property(nonatomic) uint64_t host;
@property(nonatomic) uint32_t eventId;
@end

static FaeAppearance *g_appearance;
static char g_appearance_context;
static bool g_dark;

static bool app_is_dark(void) {
    // High contrast has names of its own; this maps them to the plain ones.
    NSAppearanceName name = [NSApp.effectiveAppearance
        bestMatchFromAppearancesWithNames:@[NSAppearanceNameAqua, NSAppearanceNameDarkAqua]];
    return [name isEqualToString:NSAppearanceNameDarkAqua];
}

uint32_t fae_ui_appearance_dark(void) { return g_dark; }

uint32_t fae_ui_appearance_flips(uint32_t dark) {
    bool was = g_dark;
    g_dark = dark != 0;
    return g_dark != was;
}

@implementation FaeAppearance
- (void)observeValueForKeyPath:(NSString *)path ofObject:(id)object change:(NSDictionary *)change context:(void *)context {
    if (context != &g_appearance_context) {
        [super observeValueForKeyPath:path ofObject:object change:change context:context];
        return;
    }
    // Also reported when only the contrast changes.
    if (fae_ui_appearance_flips(app_is_dark())) post_hotkey(self.host, self.eventId);
}
@end

uint32_t fae_ui_appearance_install(uint64_t host, uint32_t event_id) {
    if (!NSThread.isMainThread || !NSApp || g_appearance) return 0;
    @autoreleasepool {
        g_appearance = [FaeAppearance new];
        g_appearance.host = host;
        g_appearance.eventId = event_id;
        [NSApp addObserver:g_appearance forKeyPath:@"effectiveAppearance" options:0 context:&g_appearance_context];
        // The caller reads this first value itself, so it needs no event.
        g_dark = app_is_dark();
    }
    return 1;
}

void fae_ui_appearance_remove(void) {
    if (!g_appearance) return;
    [NSApp removeObserver:g_appearance forKeyPath:@"effectiveAppearance" context:&g_appearance_context];
    g_appearance = nil;
}

// ---- Glyph -------------------------------------------------------------------------------------

@interface FaeGlyph : NSObject
@property(nonatomic, strong) NSStatusItem *item;
@property(nonatomic, strong) NSMenu *menu;
@property(nonatomic) uint64_t host;
@property(nonatomic) uint32_t clickId;
@property(nonatomic) uint32_t openId;
@property(nonatomic) uint32_t quitId;
@end

@implementation FaeGlyph
// These run inside pkg/ui's own [NSApp sendEvent:], which has released its shell borrow by then, so
// the event lands in the inbox the same poll is about to drain.
- (void)clicked:(NSStatusBarButton *)button {
    NSEvent *event = NSApp.currentEvent;
    bool wants_menu = event.type == NSEventTypeRightMouseUp ||
        (event.type == NSEventTypeLeftMouseUp && (event.modifierFlags & NSEventModifierFlagControl));
    if (wants_menu) {
        [self.menu popUpMenuPositioningItem:nil atLocation:NSMakePoint(0, NSMaxY(button.bounds) + 5) inView:button];
    } else {
        post_hotkey(self.host, self.clickId);
    }
}
- (void)openBar:(id)sender { (void)sender; post_hotkey(self.host, self.openId); }
- (void)quit:(id)sender { (void)sender; post_hotkey(self.host, self.quitId); }
@end

static FaeGlyph *g_glyph;

uint32_t fae_ui_glyph_set(uint32_t state, const uint8_t *label, size_t n) {
    // The shapes differ, not just the colours, and none is animated: animation would cost wake-ups.
    static NSString *const symbols[] = {@"circle", @"ellipsis.circle", @"exclamationmark.bubble.fill"};
    if (!g_glyph || state > 2) return 0;
    @autoreleasepool {
        NSString *text = text_from(label, n);
        NSImage *image = [NSImage imageWithSystemSymbolName:symbols[state] accessibilityDescription:text];
        if (!image) return 0;
        image.template = YES;
        NSStatusBarButton *button = g_glyph.item.button;
        button.image = image;
        button.accessibilityLabel = text;
        button.toolTip = text;
    }
    return 1;
}

uint32_t fae_ui_glyph_install(uint64_t host, uint32_t click_id, uint32_t open_id, uint32_t quit_id) {
    if (!NSThread.isMainThread || !NSApp || g_glyph) return 0;
    @autoreleasepool {
        FaeGlyph *glyph = [FaeGlyph new];
        glyph.host = host;
        glyph.clickId = click_id;
        glyph.openId = open_id;
        glyph.quitId = quit_id;
        glyph.menu = [[NSMenu alloc] initWithTitle:@"Fae"];
        [glyph.menu addItemWithTitle:@"Open Bar" action:@selector(openBar:) keyEquivalent:@""].target = glyph;
        [glyph.menu addItem:NSMenuItem.separatorItem];
        [glyph.menu addItemWithTitle:@"Quit Fae" action:@selector(quit:) keyEquivalent:@""].target = glyph;
        glyph.item = [NSStatusBar.systemStatusBar statusItemWithLength:NSSquareStatusItemLength];
        // Not `item.menu`: that would open the menu on a left click too.
        NSStatusBarButton *button = glyph.item.button;
        button.target = glyph;
        button.action = @selector(clicked:);
        [button sendActionOn:NSEventMaskLeftMouseUp | NSEventMaskRightMouseUp];
        g_glyph = glyph;
        return button != nil;
    }
}

void fae_ui_glyph_remove(void) {
    if (!g_glyph) return;
    [NSStatusBar.systemStatusBar removeStatusItem:g_glyph.item];
    g_glyph = nil;
}

// ---- Quit --------------------------------------------------------------------------------------

// While logging out, macOS waits only so long for each app.
enum { TERMINATE_WAIT_MS = 2000 };

static uint64_t g_quit_host;
static uint32_t g_quit_id;
static _Atomic int g_signal;
static NSArray *g_signal_sources;

static int32_t child_stop(uint64_t ms, bool leave_running);
static void child_kill(void);

static void quit_from_menu(id self, SEL sel, id sender) {
    (void)self; (void)sel; (void)sender;
    post_hotkey(g_quit_host, g_quit_id);
}

// pkg/ui answers "cancel" and sends the window a close event. That would cancel a logout, and here the
// close event only hides the panel. AppKit wants the answer now, so fae is stopped on the spot.
static NSApplicationTerminateReply terminate_now(id self, SEL sel, NSApplication *app) {
    (void)self; (void)sel; (void)app;
    child_stop(TERMINATE_WAIT_MS, true);
    return NSTerminateNow;
}

static dispatch_source_t quit_on_signal(int number) {
    signal(number, SIG_IGN);
    dispatch_source_t source = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, (uintptr_t)number, 0,
                                                      dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0));
    dispatch_source_set_event_handler(source, ^{
        int none = 0;
        if (atomic_compare_exchange_strong(&g_signal, &none, number)) {
            post_hotkey(g_quit_host, g_quit_id);
        } else {
            // Asked again: stop waiting for fae.
            child_kill();
            _exit(128 + number);
        }
    });
    dispatch_resume(source);
    return source;
}

uint32_t fae_ui_quit_install(uint64_t host, uint32_t quit_id) {
    g_quit_host = host;
    g_quit_id = quit_id;
    signal(SIGPIPE, SIG_IGN);
    NSMutableArray *sources = [NSMutableArray arrayWithObjects:quit_on_signal(SIGINT), quit_on_signal(SIGTERM), nil];
    // `nohup` sets this one to be ignored, and means it.
    struct sigaction hup;
    if (sigaction(SIGHUP, NULL, &hup) == 0 && hup.sa_handler != SIG_IGN) [sources addObject:quit_on_signal(SIGHUP)];
    g_signal_sources = sources;

    Class delegate = NSClassFromString(@"UiAppDelegate");
    Method menu = delegate ? class_getInstanceMethod(delegate, NSSelectorFromString(@"cmdQuit:")) : NULL;
    Method ask = delegate ? class_getInstanceMethod(delegate, @selector(applicationShouldTerminate:)) : NULL;
    if (!menu || !ask) return 0;
    method_setImplementation(menu, (IMP)quit_from_menu);
    method_setImplementation(ask, (IMP)terminate_now);
    return 1;
}

int32_t fae_ui_quit_signal(void) { return atomic_load(&g_signal); }

// ---- The fae process ---------------------------------------------------------------------------

// Also the process group id. Only the main thread starts and reaps it; a repeated signal may read it.
static _Atomic pid_t g_child;
static int g_child_in = -1;
static int g_child_out[2] = {-1, -1};
static bool g_child_deciding;
// What the pipe had no room for yet, in order.
static NSMutableData *g_child_unsent;
static bool g_child_flush_due;

static void child_kill(void) {
    pid_t pid = atomic_load(&g_child);
    if (pid > 0) kill(-pid, SIGKILL);
}

static void close_fd(int *fd) {
    if (*fd >= 0) close(*fd);
    *fd = -1;
}

uint64_t fae_ui_fae_beside(uint8_t *path, size_t cap) {
    char raw[PATH_MAX], real[PATH_MAX];
    uint32_t size = sizeof raw;
    if (_NSGetExecutablePath(raw, &size) != 0 || !realpath(raw, real)) return 0;
    char *slash = strrchr(real, '/');
    if (!slash) return 0;
    *slash = 0;
    int len = snprintf((char *)path, cap, "%s/fae", real);
    if (len <= 0 || (size_t)len >= cap || access((char *)path, X_OK) != 0) return 0;
    return (uint64_t)len;
}

// A pipe whose ends are above the standard descriptors. `dup2` of a descriptor onto itself would leave it
// close-on-exec, and fae without that stream.
static int pipe_above_stdio(int ends[2]) {
    int raw[2], error = 0;
    if (pipe(raw) != 0) return errno;
    for (int i = 0; i < 2; i++) {
        ends[i] = fcntl(raw[i], F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
        if (ends[i] < 0 && !error) error = errno;
    }
    close(raw[0]);
    close(raw[1]);
    return error;
}

static int spawn_child(char *const argv[], int in, int out, int err) {
    posix_spawn_file_actions_t files;
    posix_spawnattr_t attrs;
    posix_spawn_file_actions_init(&files);
    posix_spawnattr_init(&attrs);
    posix_spawn_file_actions_adddup2(&files, in, STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&files, out, STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&files, err, STDERR_FILENO);
    // fae must not inherit the signals this process ignores, its descriptors, or a Ctrl+C.
    sigset_t defaults, mask;
    sigemptyset(&mask);
    sigemptyset(&defaults);
    sigaddset(&defaults, SIGINT);
    sigaddset(&defaults, SIGTERM);
    sigaddset(&defaults, SIGHUP);
    sigaddset(&defaults, SIGPIPE);
    posix_spawnattr_setsigdefault(&attrs, &defaults);
    posix_spawnattr_setsigmask(&attrs, &mask);
    posix_spawnattr_setpgroup(&attrs, 0);
    posix_spawnattr_setflags(&attrs, POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETPGROUP |
                                         POSIX_SPAWN_CLOEXEC_DEFAULT);
    pid_t pid = 0;
    int error = posix_spawnp(&pid, argv[0], &files, &attrs, argv, environ);
    posix_spawn_file_actions_destroy(&files);
    posix_spawnattr_destroy(&attrs);
    if (error == 0) atomic_store(&g_child, pid);
    return error;
}

int32_t fae_ui_child_start(const uint8_t *args, size_t n) {
    enum { MAX_ARGS = 256 };
    if (atomic_load(&g_child) || n == 0 || args[n - 1] != 0) return EINVAL;
    char *argv[MAX_ARGS + 1];
    size_t count = 0;
    for (size_t at = 0; at < n; at += strlen((const char *)args + at) + 1) {
        if (count == MAX_ARGS) return E2BIG;
        argv[count++] = (char *)args + at;
    }
    argv[count] = NULL;

    int pipes[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
    int error = 0;
    for (int i = 0; i < 3 && !error; i++) {
        error = pipe_above_stdio(pipes[i]);
        // Ours: the write end of stdin, the read ends of the others.
        if (!error) fcntl(pipes[i][i == 0 ? 1 : 0], F_SETFL, O_NONBLOCK);
    }
    if (!error) error = spawn_child(argv, pipes[0][0], pipes[1][1], pipes[2][1]);
    close_fd(&pipes[0][0]);
    close_fd(&pipes[1][1]);
    close_fd(&pipes[2][1]);
    if (error) {
        close_fd(&pipes[0][1]);
        close_fd(&pipes[1][0]);
        close_fd(&pipes[2][0]);
        return error;
    }
    g_child_in = pipes[0][1];
    g_child_out[0] = pipes[1][0];
    g_child_out[1] = pipes[2][0];
    g_child_deciding = false;
    g_child_unsent = [NSMutableData data];
    return 0;
}

int32_t fae_ui_child_pid(void) { return atomic_load(&g_child); }

int32_t fae_ui_child_fd(uint32_t which) { return which < 2 ? g_child_out[which] : -1; }

int64_t fae_ui_child_read(uint32_t which, uint8_t *buf, size_t n) {
    if (which > 1 || g_child_out[which] < 0) return -1;
    for (;;) {
        ssize_t got = read(g_child_out[which], buf, n);
        if (got > 0) {
            if (which == 1) (void)!write(STDERR_FILENO, buf, (size_t)got);
            return got;
        }
        if (got < 0 && errno == EINTR) continue;
        if (got < 0 && errno == EAGAIN) return -1;
        close_fd(&g_child_out[which]);
        return 0;
    }
}

// Writes what is waiting, as far as the pipe has room. False if fae can never be written to again.
static bool child_flush(void) {
    if (g_child_in < 0) return false;
    while (g_child_unsent.length > 0) {
        ssize_t put = write(g_child_in, g_child_unsent.bytes, g_child_unsent.length);
        if (put < 0 && errno == EINTR) continue;
        // Full. fae does not read while it sends a message, which can take 20 s.
        if (put < 0 && errno == EAGAIN) return true;
        if (put <= 0) {
            close_fd(&g_child_in);
            if (!g_child_deciding) child_kill();
            return false;
        }
        [g_child_unsent replaceBytesInRange:NSMakeRange(0, (size_t)put) withBytes:NULL length:0];
    }
    return true;
}

// Nothing reports room in the pipe, so ask again, but only for as long as something waits.
static void child_flush_later(void) {
    if (g_child_flush_due || g_child_in < 0 || g_child_unsent.length == 0) return;
    g_child_flush_due = true;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 50 * NSEC_PER_MSEC), dispatch_get_main_queue(), ^{
        g_child_flush_due = false;
        if (child_flush()) child_flush_later();
    });
}

uint32_t fae_ui_child_write(const uint8_t *line, size_t n) {
    if (g_child_in < 0) return 0;
    // Stays small: the UI has one request open at a time.
    [g_child_unsent appendBytes:line length:n];
    if (!child_flush()) return 0;
    child_flush_later();
    return 1;
}

void fae_ui_child_deciding(uint32_t on) { g_child_deciding = on != 0; }

// Reads and drops what is left, so that fae never blocks on a full pipe while it stops.
static void drain_child(void) {
    uint8_t buf[4096];
    struct pollfd fds[2] = {{.fd = g_child_out[0], .events = POLLIN}, {.fd = g_child_out[1], .events = POLLIN}};
    poll(fds, 2, 10);
    for (uint32_t which = 0; which < 2; which++) {
        while (fae_ui_child_read(which, buf, sizeof buf) > 0) {}
    }
}

static int32_t child_stop(uint64_t ms, bool leave_running) {
    static const char stop[] = "{\"type\":\"stop\"}\n";
    pid_t pid = atomic_load(&g_child);
    if (pid <= 0) return -1;
    if (g_child_in >= 0) [g_child_unsent appendBytes:stop length:sizeof stop - 1];
    uint64_t end = fae_ui_now_ns() + ms * NSEC_PER_MSEC;
    int status = 0;
    pid_t got = 0;
    for (;;) {
        if (child_flush() && g_child_unsent.length == 0) close_fd(&g_child_in);
        got = waitpid(pid, &status, WNOHANG);
        if (got != 0 && !(got < 0 && errno == EINTR)) break;
        if (fae_ui_now_ns() >= end) {
            // Left to itself, it stops once the send is settled: closing its stdin below is the end of its
            // input. A line cut off there is no valid frame, so it can approve nothing.
            if (leave_running && g_child_deciding) break;
            child_kill();
            while ((got = waitpid(pid, &status, 0)) < 0 && errno == EINTR) {}
            break;
        }
        drain_child();
    }
    // From here on nothing in this process can signal it.
    atomic_store(&g_child, 0);
    close_fd(&g_child_in);
    drain_child();
    close_fd(&g_child_out[0]);
    close_fd(&g_child_out[1]);
    return got == pid ? status : -1;
}

int32_t fae_ui_child_stop(uint64_t ms) { return child_stop(ms, false); }

void fae_ui_error_text(int32_t code, uint8_t *buf, size_t cap) {
    if (cap) strlcpy((char *)buf, strerror(code), cap);
}

// ---- Accessibility -----------------------------------------------------------------------------

static NSString *g_dialog_label;
static NSString *(*g_ax_label_was)(id, SEL);

static NSString *dialog_or_own_label(id self, SEL sel) {
    NSString *own = g_ax_label_was(self, sel);
    if (own.length || ![[self accessibilitySubrole] isEqualToString:NSAccessibilityDialogSubrole]) return own;
    return g_dialog_label;
}

uint32_t fae_ui_ax_dialog_label(const uint8_t *label, size_t n) {
    NSString *text = text_from(label, n);
    // pkg/ui's element class. It rebuilds its labels on every change, so the getter is the place.
    Class element = NSClassFromString(@"UiA11yElement");
    Method getter = element ? class_getInstanceMethod(element, @selector(accessibilityLabel)) : NULL;
    if (!text.length || !getter) return 0;
    g_dialog_label = text;
    if (!g_ax_label_was) {
        g_ax_label_was = (NSString *(*)(id, SEL))method_getImplementation(getter);
        method_setImplementation(getter, (IMP)dialog_or_own_label);
    }
    return 1;
}

static id (*g_ax_parent_was)(id, SEL);

// pkg/ui's root elements name its Metal view as their parent, but that view is not an accessibility
// element: AppKit lists its children under the window, and from outside the parent is an AXUnknown.
static id unignored_parent(id self, SEL sel) {
    id parent = g_ax_parent_was(self, sel);
    return parent ? NSAccessibilityUnignoredAncestor(parent) : nil;
}

// AppKit found an element's window through that view, so the window now needs an answer of its own.
static id window_of_element(id self, SEL sel) {
    (void)sel;
    Class element = NSClassFromString(@"UiA11yElement");
    id node = self;
    for (int hops = 0; hops < 128 && [node isKindOfClass:element]; hops++) {
        node = g_ax_parent_was(node, @selector(accessibilityParent));
    }
    return [node isKindOfClass:NSView.class] ? ((NSView *)node).window : nil;
}

uint32_t fae_ui_ax_fix_parents(void) {
    if (g_ax_parent_was) return 1;
    Class element = NSClassFromString(@"UiA11yElement");
    Method getter = element ? class_getInstanceMethod(element, @selector(accessibilityParent)) : NULL;
    if (!getter) return 0;
    // Before the swap: the replacement calls it.
    g_ax_parent_was = (id (*)(id, SEL))method_getImplementation(getter);
    method_setImplementation(getter, (IMP)unignored_parent);
    // These two are inherited: replacing adds them to pkg/ui's class and leaves AppKit's alone.
    class_replaceMethod(element, @selector(accessibilityWindow), (IMP)window_of_element, "@@:");
    class_replaceMethod(element, @selector(accessibilityTopLevelUIElement), (IMP)window_of_element, "@@:");
    return 1;
}

// ---- VoiceOver ---------------------------------------------------------------------------------

// VoiceOver tracks the active app. The panel takes the keyboard without activating, so VoiceOver
// would stay in whatever was in front and never move to the panel.
@interface FaeVoiceOver : NSObject
@property(nonatomic) uint64_t host;
@property(nonatomic) BOOL forced;
@property(nonatomic) BOOL on;
/// The panel is up and this app has been made active for it.
@property(nonatomic) BOOL took;
/// Activation was requested since the panel last became key.
@property(nonatomic) BOOL asked;
/// Who gets the front back. Kept afterwards: a quick second summon can find this app still in front.
@property(nonatomic, strong) NSRunningApplication *previous;
@end

static FaeVoiceOver *g_vo;
static char g_vo_context;

@implementation FaeVoiceOver
// Also covers VoiceOver being turned on while the panel is already up.
- (void)observeValueForKeyPath:(NSString *)path ofObject:(id)object change:(NSDictionary *)change context:(void *)context {
    if (context != &g_vo_context) {
        [super observeValueForKeyPath:path ofObject:object change:change context:context];
        return;
    }
    dispatch_async(dispatch_get_main_queue(), ^{
        if (g_vo != self) return;
        self.on = self.forced || NSWorkspace.sharedWorkspace.isVoiceOverEnabled;
        fae_ui_vo_sync();
    });
}

// Seen here, not in fae_ui_vo_sync: a blur and a focus in one turn would look like neither.
- (void)resignedKey:(NSNotification *)note {
    (void)note;
    self.asked = NO;
}

- (void)takeFront {
    self.asked = YES;
    NSRunningApplication *front = NSWorkspace.sharedWorkspace.frontmostApplication;
    if (front && front.processIdentifier != getpid()) self.previous = front;
    self.took = YES;
    [NSApp activateIgnoringOtherApps:YES];
}

// AppKit reported the focused element when the panel became key, before VoiceOver was following this
// app. If VoiceOver was turned on later still, nothing would tell it where the focus is.
- (void)becameActive:(NSNotification *)note {
    (void)note;
    id focused = self.took ? [NSApp accessibilityFocusedUIElement] : nil;
    if (focused) NSAccessibilityPostNotification(focused, NSAccessibilityFocusedUIElementChangedNotification);
}

- (void)giveFrontBack {
    if (!self.took) return;
    self.took = NO;
    self.asked = NO;
    NSRunningApplication *target = self.previous;
    pid_t front = NSWorkspace.sharedWorkspace.frontmostApplication.processIdentifier;
    // Someone who has since switched to a third app stays there.
    if (front != getpid() && front != target.processIdentifier) return;
    bool gone = !target || target.terminated;
    if (!gone) {
        [NSApp yieldActivationToApplication:target];
        gone = ![target activateFromApplication:NSRunningApplication.currentApplication options:0];
    }
    // Otherwise VoiceOver would be left in an app without a window.
    if (gone) [NSApp hide:nil];
}
@end

void fae_ui_vo_install(uint64_t host, uint32_t force) {
    if (g_vo || !NSThread.isMainThread) return;
    g_vo = [FaeVoiceOver new];
    g_vo.host = host;
    g_vo.forced = force != 0;
    g_vo.on = g_vo.forced || NSWorkspace.sharedWorkspace.isVoiceOverEnabled;
    [NSWorkspace.sharedWorkspace addObserver:g_vo forKeyPath:@"voiceOverEnabled" options:0 context:&g_vo_context];
    NSNotificationCenter *center = NSNotificationCenter.defaultCenter;
    [center addObserver:g_vo selector:@selector(becameActive:) name:NSApplicationDidBecomeActiveNotification object:NSApp];
    [center addObserver:g_vo selector:@selector(resignedKey:) name:NSWindowDidResignKeyNotification object:panel_of(host)];
}

void fae_ui_vo_sync(void) {
    if (!g_vo.on && !g_vo.took) return;
    @autoreleasepool {
        NSWindow *window = panel_of(g_vo.host);
        if (!window.isVisible) [g_vo giveFrontBack];
        else if (window.isKeyWindow && g_vo.on && !g_vo.asked) [g_vo takeFront];
    }
}

void fae_ui_vo_remove(void) {
    if (!g_vo) return;
    [NSNotificationCenter.defaultCenter removeObserver:g_vo];
    [NSWorkspace.sharedWorkspace removeObserver:g_vo forKeyPath:@"voiceOverEnabled" context:&g_vo_context];
    [g_vo giveFrontBack];
    g_vo = nil;
}

// ---- Log ---------------------------------------------------------------------------------------

static FILE *g_log;

uint32_t fae_ui_log_open(const uint8_t *path, size_t n) {
    char name[PATH_MAX];
    if (n == 0 || n >= sizeof name) return 0;
    memcpy(name, path, n);
    name[n] = 0;
    int fd = open(name, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    g_log = fd < 0 ? NULL : fdopen(fd, "a");
    return g_log ? 1 : 0;
}

void fae_ui_log_line(const uint8_t *line, size_t n) {
    if (!g_log) return;
    fwrite(line, 1, n, g_log);
    fputc('\n', g_log);
    fflush(g_log);
}
