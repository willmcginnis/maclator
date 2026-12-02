/* thread_get_state(ARM_THREAD_STATE64) as macOS's sampling tools ask it (CoreSymbolication: count 68).
 *
 *   thread_state self      about threads of this process
 *   thread_state self engine   the same, holding a translator to its stated answer for a thread of the asking process:
 *                          KERN_FAILURE (it cannot really suspend one), never a state
 *   thread_state inspect   about threads of a child (this program, "target"), whose task port it hands over through
 *                          a port registered with mach_ports_register; the threads come from task_threads, as a
 *                          sampler gets them
 *
 * Each row prints PASS or FAIL; the exit status is 0 only when every row passed. A pc or lr "inside" a function
 * means within a fixed window from that function's start. The rows are written to hold on a native arm64 Mac too,
 * except where a row says what a translator may answer instead:
 *   blocked   a thread blocked in read(): KERN_SUCCESS, pc inside read (after its svc), lr inside its caller, sp and fp
 *             on its stack; asked about a thread of the asking process ("self"), a translator that cannot really suspend
 *             a thread may answer KERN_FAILURE instead, never another state ("self engine": KERN_FAILURE only)
 *   selftask  (self) the same thread through task_threads(mach_task_self()), as a sampler of itself would get it
 *   readport  (inspect) the same through a read port (TASK_READ_PORT, task_threads on it), as CoreSymbolication's
 *             task_read_for_pid gives
 *   count67   the same thread with a count one short: KERN_INVALID_ARGUMENT
 *   running   a thread in a loop with no system call: KERN_SUCCESS with pc inside spin_fn, or KERN_FAILURE (no whole
 *             state published); never another pc
 *   waiting   (inspect) the child's main thread, waiting in pause(): KERN_SUCCESS, sp and fp on its stack, pc inside
 *             __sigsuspend or sigsuspend when either name resolves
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

static volatile uint64_t spins;
static int fds[2];
static volatile uint64_t stack_of_block, stack_of_main;
static volatile uint64_t tid_spin, tid_block;
static _Atomic int block_ready;

__attribute__((noinline)) static void *spin_fn(void *a) {
  (void)a;
  pthread_threadid_np(NULL, (uint64_t *)&tid_spin);
  for (;;) {
    spins++;
    __asm__ volatile("" ::: "memory");
  }
  return NULL;
}

__attribute__((noinline)) static void *block_fn(void *a) {
  (void)a;
  volatile char here = 0;
  stack_of_block = (uint64_t)(uintptr_t)&here;
  pthread_threadid_np(NULL, (uint64_t *)&tid_block);
  char c;
  for (;;) {
    atomic_store(&block_ready, 1);
    if (read(fds[0], &c, 1) <= 0) pause();
  }
  return NULL;
}

static void start(pthread_t *ps, pthread_t *pb) {
  if (pipe(fds) != 0) { perror("pipe"); exit(3); }
  pthread_create(ps, NULL, spin_fn, NULL);
  pthread_create(pb, NULL, block_fn, NULL);
  for (int i = 0; i < 500 && (!tid_spin || !tid_block || spins < 1000 || !atomic_load(&block_ready)); i++) usleep(10000);
  usleep(300000); /* the blocked thread is in read by now: it set block_ready just before calling it */
}

typedef struct {
  uint64_t read_fn, block_fn, spin_fn, stack_block, stack_main, tid_spin, tid_block, tid_main, sigsusp[2];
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

static kern_return_t get(thread_act_t t, uint64_t st[34], mach_msg_type_number_t want, mach_msg_type_number_t *got) {
  memset(st, 0, 34 * 8);
  *got = want;
  return thread_get_state(t, ARM_THREAD_STATE64, (thread_state_t)st, got);
}

#define IN(v, lo, n) ((v) >= (lo) && (v) < (lo) + (n))
/* Pointer authentication bits sit above the 47-bit user address space. */
#define PLAIN(v) ((v) & 0x00007fffffffffffULL)

static void check_blocked(const char *name, thread_act_t t, const addrs_t *a, int failure_ok) {
  uint64_t st[34];
  mach_msg_type_number_t n;
  kern_return_t kr = get(t, st, ARM_THREAD_STATE64_COUNT, &n);
  uint64_t pc = PLAIN(st[32]), lr = PLAIN(st[30]), sp = st[31], fp = PLAIN(st[29]);
  int ok = kr == KERN_SUCCESS && n == ARM_THREAD_STATE64_COUNT && IN(pc, a->read_fn + 4, 0x40) && IN(lr, a->block_fn, 0x200) &&
           sp <= a->stack_block && a->stack_block - sp < 0x10000 && fp >= sp && fp - sp < 0x10000;
  row(name, ok || (failure_ok && kr == KERN_FAILURE), "kr=%d count=%u pc=%#llx (read %#llx) lr=%#llx (block_fn %#llx) sp=%#llx fp=%#llx (stack %#llx)%s",
      kr, n, pc, a->read_fn, lr, a->block_fn, sp, fp, a->stack_block, failure_ok ? " [KERN_FAILURE allowed]" : "");
  kr = get(t, st, ARM_THREAD_STATE64_COUNT - 1, &n);
  row("count67", kr == KERN_INVALID_ARGUMENT, "kr=%d (want %d)", kr, KERN_INVALID_ARGUMENT);
}

static void check_running(thread_act_t t, const addrs_t *a) {
  uint64_t st[34];
  mach_msg_type_number_t n;
  kern_return_t kr = get(t, st, ARM_THREAD_STATE64_COUNT, &n);
  uint64_t pc = PLAIN(st[32]);
  int ok = (kr == KERN_SUCCESS && IN(pc, a->spin_fn, 0x100)) || kr == KERN_FAILURE;
  row("running", ok, "kr=%d pc=%#llx (spin_fn %#llx)", kr, pc, a->spin_fn);
}

static void check_waiting(thread_act_t t, const addrs_t *a) {
  uint64_t st[34];
  mach_msg_type_number_t n;
  kern_return_t kr = get(t, st, ARM_THREAD_STATE64_COUNT, &n);
  uint64_t sp = st[31], fp = PLAIN(st[29]), pc = PLAIN(st[32]);
  int named = a->sigsusp[0] || a->sigsusp[1];
  int at = (a->sigsusp[0] && IN(pc, a->sigsusp[0], 0x40)) || (a->sigsusp[1] && IN(pc, a->sigsusp[1], 0x40));
  int ok = kr == KERN_SUCCESS && sp <= a->stack_main && a->stack_main - sp < 0x10000 && fp >= sp && (!named || at);
  row("waiting", ok, "kr=%d pc=%#llx (__sigsuspend %#llx, sigsuspend %#llx) sp=%#llx fp=%#llx (stack %#llx)", kr, pc,
      a->sigsusp[0], a->sigsusp[1], sp, fp, a->stack_main);
}

static uint64_t tid_of_port(thread_act_t t) {
  thread_identifier_info_data_t id;
  mach_msg_type_number_t c = THREAD_IDENTIFIER_INFO_COUNT;
  if (thread_info(t, THREAD_IDENTIFIER_INFO, (thread_info_t)&id, &c) != KERN_SUCCESS) return 0;
  return id.thread_id;
}

static void fill(addrs_t *a) {
  volatile char here = 0;
  a->read_fn = (uint64_t)(uintptr_t)dlsym(RTLD_DEFAULT, "read");
  a->block_fn = (uint64_t)(uintptr_t)block_fn;
  a->spin_fn = (uint64_t)(uintptr_t)spin_fn;
  a->stack_block = stack_of_block;
  a->stack_main = stack_of_main ? stack_of_main : (uint64_t)(uintptr_t)&here;
  a->tid_spin = tid_spin;
  a->tid_block = tid_block;
  pthread_threadid_np(NULL, &a->tid_main);
  a->sigsusp[0] = (uint64_t)(uintptr_t)dlsym(RTLD_DEFAULT, "__sigsuspend");
  a->sigsusp[1] = (uint64_t)(uintptr_t)dlsym(RTLD_DEFAULT, "sigsuspend");
}

static int strict_failure; /* "self engine": a thread of the asking process gets KERN_FAILURE, nothing else */

static void check_own(const char *name, thread_act_t t, const addrs_t *a) {
  if (!strict_failure) {
    check_blocked(name, t, a, 1);
    return;
  }
  uint64_t st[34];
  mach_msg_type_number_t n;
  kern_return_t kr = get(t, st, ARM_THREAD_STATE64_COUNT, &n);
  row(name, kr == KERN_FAILURE, "kr=%d (want %d: a thread of the asking process) pc=%#llx", kr, KERN_FAILURE, PLAIN(st[32]));
  kr = get(t, st, ARM_THREAD_STATE64_COUNT - 1, &n);
  row("count67", kr == KERN_INVALID_ARGUMENT, "kr=%d (want %d)", kr, KERN_INVALID_ARGUMENT);
}

static int run_self(void) {
  pthread_t ps, pb;
  start(&ps, &pb);
  addrs_t a;
  fill(&a);
  check_own("blocked", pthread_mach_thread_np(pb), &a);
  thread_act_array_t th = NULL;
  mach_msg_type_number_t nth = 0;
  kern_return_t kr = task_threads(mach_task_self(), &th, &nth);
  int found = 0;
  for (mach_msg_type_number_t i = 0; kr == KERN_SUCCESS && i < nth; i++) {
    if (tid_of_port(th[i]) == a.tid_block) { check_own("selftask", th[i], &a); found = 1; }
  }
  row("selflist", kr == KERN_SUCCESS && found, "task_threads(self) kr=%d n=%u found=%d", kr, nth, found);
  check_running(pthread_mach_thread_np(ps), &a);
  row("ids", tid_of_port(pthread_mach_thread_np(pb)) == a.tid_block, "thread_info %llu, pthread %llu",
      tid_of_port(pthread_mach_thread_np(pb)), a.tid_block);
  return failures ? 1 : 0;
}

typedef struct {
  mach_msg_header_t h;
  mach_msg_body_t body;
  mach_msg_port_descriptor_t task;
  addrs_t a;
} hand_t;

static int run_target(void) {
  volatile char here = 0;
  stack_of_main = (uint64_t)(uintptr_t)&here;
  pthread_t ps, pb;
  start(&ps, &pb);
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
  fill(&m.a);
  if (mach_msg(&m.h, MACH_SEND_MSG, sizeof m, 0, MACH_PORT_NULL, MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) != KERN_SUCCESS) return 5;
  for (;;) pause(); /* the inspector waits 300 ms after the handoff before it asks about this thread */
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
  row("handoff", kr == KERN_SUCCESS, "kr=%#x child %d", kr, pid);
  usleep(300000); /* the child's main thread is in pause() by now */
  if (kr == KERN_SUCCESS) {
    task_t task = r.m.task.name;
    thread_act_array_t th = NULL;
    mach_msg_type_number_t nth = 0;
    kr = task_threads(task, &th, &nth);
    row("threads", kr == KERN_SUCCESS && nth >= 3, "kr=%d n=%u", kr, nth);
    int seen = 0;
    for (mach_msg_type_number_t i = 0; kr == KERN_SUCCESS && i < nth; i++) {
      uint64_t id = tid_of_port(th[i]);
      if (id && id == r.m.a.tid_block) { check_blocked("blocked", th[i], &r.m.a, 0); seen |= 1; }
      else if (id && id == r.m.a.tid_spin) { check_running(th[i], &r.m.a); seen |= 2; }
      else if (id && id == r.m.a.tid_main) { check_waiting(th[i], &r.m.a); seen |= 4; }
    }
    row("found", seen == 7, "threads matched by id: %d of 7", seen);
    mach_port_t rport = MACH_PORT_NULL;
    kr = task_get_special_port(task, TASK_READ_PORT, &rport);
    thread_act_array_t rth = NULL;
    mach_msg_type_number_t nr = 0;
    kern_return_t kr2 = kr == KERN_SUCCESS ? task_threads(rport, &rth, &nr) : kr;
    int found = 0;
    for (mach_msg_type_number_t i = 0; kr2 == KERN_SUCCESS && i < nr; i++) {
      if (tid_of_port(rth[i]) == r.m.a.tid_block) { check_blocked("readport", rth[i], &r.m.a, 0); found = 1; }
    }
    row("readlist", kr == KERN_SUCCESS && kr2 == KERN_SUCCESS && found, "task_get_special_port(READ) kr=%d task_threads kr=%d n=%u found=%d", kr, kr2, nr, found);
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
  fprintf(stderr, "usage: thread_state self|inspect\n");
  return 2;
}
