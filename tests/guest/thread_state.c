/* thread_get_state(ARM_THREAD_STATE64) as macOS's sampling tools ask it (CoreSymbolication: count 68).
 *
 *   thread_state self      about threads of this process
 *   thread_state self engine   the same, holding a translator to its stated answer for a thread of the asking process:
 *                          KERN_FAILURE (it cannot really suspend one), never a state
 *   thread_state inspect   about threads of a child (this program, "target"), whose task port it hands over through
 *                          a port registered with mach_ports_register; the threads come from task_threads, as a
 *                          sampler gets them
 *
 * Each row prints PASS or FAIL; the exit status is 0 only when every row passed. Before asking, the test waits up to
 * 10 s for the kernel to report the blocked thread (and, in inspect, the main thread) waiting (THREAD_BASIC_INFO
 * run_state); if it does not, "ready" fails and the rows are asked anyway. The spinning thread is asked about while it
 * runs. A pc or lr "inside" a function means within a fixed window from that function's start. The rows are written to
 * hold on a native arm64 Mac too, except where a row says what a translator may answer instead:
 *   ready     the threads started and the asked ones are waiting in the kernel
 *   blocked   a thread blocked in read(): KERN_SUCCESS, count 68, pc inside read (after its svc), lr inside its caller,
 *             sp and fp inside its stack; asked about a thread of the asking process ("self"), a translator that cannot
 *             really suspend a thread may answer KERN_FAILURE instead, never another state ("self engine": KERN_FAILURE
 *             only)
 *   selftask  (self) the same thread through task_threads(mach_task_self()), as a sampler of itself would get it
 *   readport  (inspect) the same through a read port (TASK_READ_PORT, task_threads on it), as CoreSymbolication's
 *             task_read_for_pid gives
 *   count67   the same thread with a count one short: KERN_INVALID_ARGUMENT
 *   running   a thread in a loop with no system call: KERN_SUCCESS with pc inside spin_fn, or KERN_FAILURE (no whole
 *             state published); never another pc ("self engine": KERN_FAILURE only)
 *   waiting   (inspect) the child's main thread, waiting in pause(): KERN_SUCCESS, count 68, sp and fp inside its stack,
 *             pc inside __sigsuspend or sigsuspend (a row that cannot name either fails: the wait site is unverified)
 */
#include <dlfcn.h>
#include <mach/mach.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

static _Atomic uint64_t spins;
static int fds[2];
static _Atomic uint64_t tid_spin, tid_block;
static _Atomic int block_ready;

__attribute__((noinline)) static void *spin_fn(void *a) {
  (void)a;
  uint64_t t = 0;
  pthread_threadid_np(NULL, &t);
  atomic_store(&tid_spin, t);
  for (;;) {
    atomic_fetch_add_explicit(&spins, 1, memory_order_relaxed);
  }
  return NULL;
}

__attribute__((noinline)) static void *block_fn(void *a) {
  (void)a;
  uint64_t t = 0;
  pthread_threadid_np(NULL, &t);
  atomic_store(&tid_block, t);
  char c;
  for (;;) {
    atomic_store(&block_ready, 1);
    if (read(fds[0], &c, 1) <= 0) pause();
  }
  return NULL;
}

typedef struct {
  uint64_t lo, hi; /* [lo, hi): the thread's stack */
} range_t;

typedef struct {
  uint64_t read_fn, block_fn, spin_fn, tid_spin, tid_block, tid_main, sigsusp[2];
  range_t stack_block, stack_main;
} addrs_t;

static int failures;

static void row(const char *name, int ok, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void row(const char *name, int ok, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  printf("%s %-8s ", ok ? "PASS" : "FAIL", name);
  vprintf(fmt, ap);
  printf("\n");
  va_end(ap);
  if (!ok) failures++;
}

static range_t stack_of(pthread_t p) {
  uint64_t hi = (uint64_t)(uintptr_t)pthread_get_stackaddr_np(p);
  return (range_t){hi - pthread_get_stacksize_np(p), hi};
}

/* Wait until the kernel reports `t` waiting (up to 10 s). */
static int wait_waiting(thread_act_t t) {
  for (int i = 0; i < 200; i++) {
    thread_basic_info_data_t b;
    mach_msg_type_number_t c = THREAD_BASIC_INFO_COUNT;
    if (thread_info(t, THREAD_BASIC_INFO, (thread_info_t)&b, &c) == KERN_SUCCESS && b.run_state == TH_STATE_WAITING) return 1;
    usleep(50000);
  }
  return 0;
}

/* Start the two threads; 1 when both report their ids and the spinner spins, within 10 s. */
static int start(pthread_t *ps, pthread_t *pb) {
  if (pipe(fds) != 0) { perror("pipe"); exit(3); }
  if (pthread_create(ps, NULL, spin_fn, NULL) != 0 || pthread_create(pb, NULL, block_fn, NULL) != 0) return 0;
  for (int i = 0; i < 1000; i++) {
    if (atomic_load(&tid_spin) && atomic_load(&tid_block) && atomic_load(&block_ready) && atomic_load(&spins) > 1000) return 1;
    usleep(10000);
  }
  return 0;
}

static kern_return_t get(thread_act_t t, uint64_t st[34], mach_msg_type_number_t want, mach_msg_type_number_t *got) {
  memset(st, 0, 34 * 8);
  *got = want;
  return thread_get_state(t, ARM_THREAD_STATE64, (thread_state_t)st, got);
}

#define IN(v, lo, n) ((v) >= (lo) && (v) < (lo) + (n))
#define INR(v, r) ((v) >= (r).lo && (v) < (r).hi)
/* Pointer authentication bits sit above the 47-bit user address space. */
#define PLAIN(v) ((v) & 0x00007fffffffffffULL)

static int strict_failure; /* "self engine": a thread of the asking process gets KERN_FAILURE, nothing else */

static void check_blocked(const char *name, thread_act_t t, const addrs_t *a, int own) {
  uint64_t st[34];
  mach_msg_type_number_t n;
  kern_return_t kr = get(t, st, ARM_THREAD_STATE64_COUNT, &n);
  uint64_t pc = PLAIN(st[32]), lr = PLAIN(st[30]), sp = st[31], fp = PLAIN(st[29]);
  int right = kr == KERN_SUCCESS && n == ARM_THREAD_STATE64_COUNT && IN(pc, a->read_fn + 4, 0x40) && IN(lr, a->block_fn, 0x200) &&
              INR(sp, a->stack_block) && INR(fp, a->stack_block) && fp >= sp;
  int ok = own ? (strict_failure ? kr == KERN_FAILURE : (right || kr == KERN_FAILURE)) : right;
  row(name, ok, "kr=%d count=%u pc=%#llx (read %#llx) lr=%#llx (block_fn %#llx) sp=%#llx fp=%#llx (stack %#llx-%#llx)%s", kr, n, pc,
      a->read_fn, lr, a->block_fn, sp, fp, a->stack_block.lo, a->stack_block.hi,
      own ? (strict_failure ? " [own thread: KERN_FAILURE only]" : " [own thread: KERN_FAILURE allowed]") : "");
  kr = get(t, st, ARM_THREAD_STATE64_COUNT - 1, &n);
  row("count67", kr == KERN_INVALID_ARGUMENT, "kr=%d (want %d)", kr, KERN_INVALID_ARGUMENT);
}

static void check_running(thread_act_t t, const addrs_t *a, int own) {
  uint64_t st[34];
  mach_msg_type_number_t n;
  kern_return_t kr = get(t, st, ARM_THREAD_STATE64_COUNT, &n);
  uint64_t pc = PLAIN(st[32]);
  int ok = (own && strict_failure) ? kr == KERN_FAILURE : ((kr == KERN_SUCCESS && IN(pc, a->spin_fn, 0x100)) || kr == KERN_FAILURE);
  row("running", ok, "kr=%d pc=%#llx (spin_fn %#llx)%s", kr, pc, a->spin_fn, (own && strict_failure) ? " [own thread: KERN_FAILURE only]" : "");
}

static void check_waiting(thread_act_t t, const addrs_t *a) {
  uint64_t st[34];
  mach_msg_type_number_t n;
  kern_return_t kr = get(t, st, ARM_THREAD_STATE64_COUNT, &n);
  uint64_t sp = st[31], fp = PLAIN(st[29]), pc = PLAIN(st[32]);
  int at = (a->sigsusp[0] && IN(pc, a->sigsusp[0], 0x40)) || (a->sigsusp[1] && IN(pc, a->sigsusp[1], 0x40));
  int ok = kr == KERN_SUCCESS && n == ARM_THREAD_STATE64_COUNT && INR(sp, a->stack_main) && INR(fp, a->stack_main) && fp >= sp && at;
  row("waiting", ok, "kr=%d count=%u pc=%#llx (__sigsuspend %#llx, sigsuspend %#llx%s) sp=%#llx fp=%#llx (stack %#llx-%#llx)", kr, n, pc,
      a->sigsusp[0], a->sigsusp[1], (a->sigsusp[0] || a->sigsusp[1]) ? "" : ": neither resolves, the wait site is unverified", sp, fp,
      a->stack_main.lo, a->stack_main.hi);
}

static uint64_t tid_of_port(thread_act_t t) {
  thread_identifier_info_data_t id;
  mach_msg_type_number_t c = THREAD_IDENTIFIER_INFO_COUNT;
  if (thread_info(t, THREAD_IDENTIFIER_INFO, (thread_info_t)&id, &c) != KERN_SUCCESS) return 0;
  return id.thread_id;
}

static void fill(addrs_t *a, pthread_t pb) {
  a->read_fn = (uint64_t)(uintptr_t)dlsym(RTLD_DEFAULT, "read");
  a->block_fn = (uint64_t)(uintptr_t)block_fn;
  a->spin_fn = (uint64_t)(uintptr_t)spin_fn;
  a->stack_block = stack_of(pb);
  a->stack_main = stack_of(pthread_self());
  a->tid_spin = atomic_load(&tid_spin);
  a->tid_block = atomic_load(&tid_block);
  pthread_threadid_np(NULL, &a->tid_main);
  a->sigsusp[0] = (uint64_t)(uintptr_t)dlsym(RTLD_DEFAULT, "__sigsuspend");
  a->sigsusp[1] = (uint64_t)(uintptr_t)dlsym(RTLD_DEFAULT, "sigsuspend");
}

static int run_self(void) {
  pthread_t ps, pb;
  int started = start(&ps, &pb);
  int waiting = started && wait_waiting(pthread_mach_thread_np(pb));
  row("ready", started && waiting, "threads started %d, the blocked one waiting %d", started, waiting);
  if (!started) return 1;
  addrs_t a;
  fill(&a, pb);
  check_blocked("blocked", pthread_mach_thread_np(pb), &a, 1);
  thread_act_array_t th = NULL;
  mach_msg_type_number_t nth = 0;
  kern_return_t kr = task_threads(mach_task_self(), &th, &nth);
  int found = 0;
  for (mach_msg_type_number_t i = 0; kr == KERN_SUCCESS && i < nth; i++) {
    if (tid_of_port(th[i]) == a.tid_block) { check_blocked("selftask", th[i], &a, 1); found = 1; }
  }
  row("selflist", kr == KERN_SUCCESS && found, "task_threads(self) kr=%d n=%u found=%d", kr, nth, found);
  check_running(pthread_mach_thread_np(ps), &a, 1);
  row("ids", tid_of_port(pthread_mach_thread_np(pb)) == a.tid_block, "thread_info %llu, pthread %llu",
      tid_of_port(pthread_mach_thread_np(pb)), a.tid_block);
  return failures ? 1 : 0;
}

typedef struct {
  mach_msg_header_t h;
  mach_msg_body_t body;
  mach_msg_port_descriptor_t task;
  addrs_t a;
  int32_t started;
} hand_t;

static int run_target(void) {
  pthread_t ps, pb;
  int started = start(&ps, &pb);
  mach_port_t *reg = NULL;
  mach_msg_type_number_t nreg = 0;
  if (mach_ports_lookup(mach_task_self(), &reg, &nreg) != KERN_SUCCESS || nreg < 1 || reg[0] == MACH_PORT_NULL) return 4;
  hand_t m;
  memset(&m, 0, sizeof m);
  m.h.msgh_bits = MACH_MSGH_BITS_SET(MACH_MSG_TYPE_COPY_SEND, 0, 0, MACH_MSGH_BITS_COMPLEX);
  m.h.msgh_size = sizeof m;
  m.h.msgh_remote_port = reg[0];
  m.h.msgh_id = 0x7473;
  m.body.msgh_descriptor_count = 1;
  mach_port_t tp = MACH_PORT_NULL;
  if (task_get_special_port(mach_task_self(), TASK_KERNEL_PORT, &tp) != KERN_SUCCESS) tp = mach_task_self();
  m.task.name = tp;
  m.task.disposition = MACH_MSG_TYPE_COPY_SEND;
  m.task.type = MACH_MSG_PORT_DESCRIPTOR;
  if (started) fill(&m.a, pb);
  m.started = started;
  if (mach_msg(&m.h, MACH_SEND_MSG, sizeof m, 0, MACH_PORT_NULL, MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) != KERN_SUCCESS) return 5;
  for (;;) pause(); /* the inspector waits up to 10 s for the kernel to report this thread waiting, then asks about it */
}

static int run_inspect(const char *self) {
  mach_port_t rp;
  if (mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &rp) != KERN_SUCCESS) return 3;
  mach_port_insert_right(mach_task_self(), rp, rp, MACH_MSG_TYPE_MAKE_SEND);
  mach_port_t regs[1] = {rp};
  if (mach_ports_register(mach_task_self(), regs, 1) != KERN_SUCCESS) return 3;
  pid_t pid = 0;
  char *argv[] = {(char *)self, (char *)"target", NULL};
  if (posix_spawn(&pid, self, NULL, NULL, argv, environ) != 0) return 3;
  struct {
    hand_t m;
    mach_msg_trailer_t t;
    char pad[64];
  } r;
  memset(&r, 0, sizeof r);
  kern_return_t kr = mach_msg(&r.m.h, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof r, rp, 20000, MACH_PORT_NULL);
  row("handoff", kr == KERN_SUCCESS && r.m.started, "kr=%#x child %d, its threads started %d", kr, pid, r.m.started);
  if (kr == KERN_SUCCESS && r.m.started) {
    task_t task = r.m.task.name;
    thread_act_array_t th = NULL;
    mach_msg_type_number_t nth = 0;
    kr = task_threads(task, &th, &nth);
    row("threads", kr == KERN_SUCCESS && nth >= 3, "kr=%d n=%u", kr, nth);
    thread_act_t tb = MACH_PORT_NULL, ts = MACH_PORT_NULL, tm = MACH_PORT_NULL;
    for (mach_msg_type_number_t i = 0; kr == KERN_SUCCESS && i < nth; i++) {
      uint64_t id = tid_of_port(th[i]);
      if (id && id == r.m.a.tid_block) tb = th[i];
      else if (id && id == r.m.a.tid_spin) ts = th[i];
      else if (id && id == r.m.a.tid_main) tm = th[i];
    }
    int found = tb && ts && tm;
    int waiting = found && wait_waiting(tb) && wait_waiting(tm);
    row("ready", found && waiting, "threads matched by id %d, the blocked and the main thread waiting %d", found, waiting);
    if (found) {
      check_blocked("blocked", tb, &r.m.a, 0);
      check_running(ts, &r.m.a, 0);
      check_waiting(tm, &r.m.a);
    }
    mach_port_t rport = MACH_PORT_NULL;
    kr = task_get_special_port(task, TASK_READ_PORT, &rport);
    thread_act_array_t rth = NULL;
    mach_msg_type_number_t nr = 0;
    kern_return_t kr2 = kr == KERN_SUCCESS ? task_threads(rport, &rth, &nr) : kr;
    int rfound = 0;
    for (mach_msg_type_number_t i = 0; kr2 == KERN_SUCCESS && i < nr; i++) {
      if (tid_of_port(rth[i]) == r.m.a.tid_block) { check_blocked("readport", rth[i], &r.m.a, 0); rfound = 1; }
    }
    row("readlist", kr == KERN_SUCCESS && kr2 == KERN_SUCCESS && rfound, "task_get_special_port(READ) kr=%d task_threads kr=%d n=%u found=%d",
        kr, kr2, nr, rfound);
  }
  kill(pid, SIGKILL);
  int st = 0;
  waitpid(pid, &st, 0);
  return failures ? 1 : 0;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  if (argc >= 2 && strcmp(argv[1], "self") == 0) {
    strict_failure = argc >= 3 && strcmp(argv[2], "engine") == 0;
    return run_self();
  }
  if (argc >= 2 && strcmp(argv[1], "target") == 0) return run_target();
  if (argc >= 2 && strcmp(argv[1], "inspect") == 0) return run_inspect(argv[0]);
  fprintf(stderr, "usage: thread_state self [engine] | inspect\n");
  return 2;
}
