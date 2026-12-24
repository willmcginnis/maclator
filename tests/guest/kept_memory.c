// Memory a program gives back, or gives away in a message, by the length it asked for: nothing of it may be left in the program's map,
// for what is left keeps all of it in the system's memory. The lengths are no multiple of 16 KiB, as a program told that a page is 4 KiB
// asks for them, and what is counted are the regions with a tag of this program's own (mach_vm_region), right after the last went:
// nothing more is allocated first. Prints one line a question; run it natively on an Apple silicon Mac and under the engine, the lines
// must be the same (tests/check_memory_protections.py). With an argument it says on the error output what an allocation and a message
// take, too.
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define SELF mach_task_self()
#define OURS VM_MEMORY_APPLICATION_SPECIFIC_1
#define OTHER VM_MAKE_TAG(VM_MEMORY_APPLICATION_SPECIFIC_1 + 1)

typedef mach_vm_address_t addr;
typedef struct { mach_msg_header_t h; mach_msg_body_t b; mach_msg_ool_descriptor_t d; } out_t;
typedef struct { out_t m; mach_msg_trailer_t t; char room[64]; } in_t;

static void say(const char *how, const char *what, int yes) { printf("%-34s %-44s %s\n", how, what, yes ? "yes" : "no"); fflush(stdout); }

// How many regions have the tag, but for those in [from, to).
static int regions_beside(unsigned tag, addr from, addr to) {
  addr a = 0;
  mach_vm_size_t n = 0;
  int c = 0;
  for (;; a += n) {
    vm_region_extended_info_data_t i;
    mach_msg_type_number_t k = VM_REGION_EXTENDED_INFO_COUNT;
    mach_port_t o = MACH_PORT_NULL;
    if (mach_vm_region(SELF, &a, &n, VM_REGION_EXTENDED_INFO, (vm_region_info_t)&i, &k, &o) != KERN_SUCCESS) return c;
    c += i.user_tag == tag && !(a >= from && a + n <= to);
  }
}

static int regions(unsigned tag) { return regions_beside(tag, 0, 0); }

static addr allocated(size_t len) {
  addr at = 0;
  return mach_vm_allocate(SELF, &at, len, VM_FLAGS_ANYWHERE | VM_MAKE_TAG(OURS)) == KERN_SUCCESS ? at : 0;
}

static addr mapped(size_t len) {
  addr at = 0;
  return mach_vm_map(SELF, &at, len, 0, VM_FLAGS_ANYWHERE | VM_MAKE_TAG(OURS), MEMORY_OBJECT_NULL, 0, FALSE, VM_PROT_DEFAULT, VM_PROT_ALL, VM_INHERIT_DEFAULT) == KERN_SUCCESS ? at : 0;
}

static addr by_mmap(size_t len) {
  void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, VM_MAKE_TAG(OURS), 0);
  return p == MAP_FAILED ? 0 : (addr)(uintptr_t)p;
}

// Allocate and free, with a tag of its own.
static void allocate_more(int times) {
  for (int i = 0; i < times; i++) {
    addr at = 0;
    if (mach_vm_allocate(SELF, &at, 0x1000, VM_FLAGS_ANYWHERE | OTHER) == KERN_SUCCESS) mach_vm_deallocate(SELF, at, 0x1000);
  }
}

static mach_port_t new_port(void) {
  mach_port_t p = MACH_PORT_NULL;
  if (mach_port_allocate(SELF, MACH_PORT_RIGHT_RECEIVE, &p) || mach_port_insert_right(SELF, p, p, MACH_MSG_TYPE_MAKE_SEND)) return MACH_PORT_NULL;
  return p;
}

// Send [at, at + len) to p, giving it away, receive it and give back what came. Whether it came as it was sent.
static int sent(mach_port_t p, addr at, size_t len, unsigned char byte) {
  out_t s;
  in_t r;
  memset(&s, 0, sizeof s);
  memset(&r, 0, sizeof r);
  s.h.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, 0) | MACH_MSGH_BITS_COMPLEX;
  s.h.msgh_size = sizeof s;
  s.h.msgh_remote_port = p;
  s.b.msgh_descriptor_count = 1;
  s.d.address = (void *)(uintptr_t)at;
  s.d.size = (mach_msg_size_t)len;
  s.d.deallocate = TRUE;
  s.d.copy = MACH_MSG_VIRTUAL_COPY;
  s.d.type = MACH_MSG_OOL_DESCRIPTOR;
  if (mach_msg(&s.h, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof s, 0, MACH_PORT_NULL, 5000, MACH_PORT_NULL)) return 0;
  if (mach_msg(&r.m.h, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof r, p, 5000, MACH_PORT_NULL)) return 0;
  const unsigned char *g = r.m.d.address;
  const int whole = r.m.d.size == len && g[0] == byte && g[len - 1] == byte;
  return mach_vm_deallocate(SELF, (addr)(uintptr_t)g, len) == KERN_SUCCESS && whole;
}

typedef struct { addr (*get)(size_t); int way, seed, wrong; } job_t; // way: 0 freed by mach_vm_deallocate, 1 by munmap, 2 sent, 3 by turns

// Rounds of: two allocations, both written; one goes, the other must have kept what was in it; then that goes too.
static void *work(void *v) {
  job_t *j = v;
  static const size_t lens[] = {0x1000, 0x5000, 0x2800, 0x41000, 0xf000};
  const mach_port_t p = new_port();
  j->wrong = p == MACH_PORT_NULL;
  for (int i = 0; i < 60; i++) {
    const size_t len = lens[(i + j->seed) % 5];
    const unsigned char one = (unsigned char)(i + 1), two = (unsigned char)(i + 101);
    const int way = j->way == 3 ? (i + j->seed) % 3 : j->way;
    addr a = j->get(len), b = j->get(len);
    if (!a || !b) { j->wrong++; return NULL; }
    memset((void *)(uintptr_t)a, one, len);
    memset((void *)(uintptr_t)b, two, len);
    for (int k = 0; k < 2; k++) {
      const addr at = k ? b : a;
      const int done = way == 0 ? mach_vm_deallocate(SELF, at, len) == KERN_SUCCESS : way == 1 ? munmap((void *)(uintptr_t)at, len) == 0 : sent(p, at, len, k ? two : one);
      j->wrong += !done;
      if (!k) {
        allocate_more(1);
        for (size_t o = 0; o < len; o += 0x7ff) j->wrong += ((unsigned char *)(uintptr_t)b)[o] != two;
      }
    }
  }
  mach_port_mod_refs(SELF, p, MACH_PORT_RIGHT_RECEIVE, -1);
  mach_port_deallocate(SELF, p);
  return NULL;
}

// A message with other things in it: a right to a port, memory that is only lent, and one or two pieces that are given away.
typedef struct { mach_msg_header_t h; mach_msg_body_t b; mach_msg_port_descriptor_t p; mach_msg_ool_descriptor_t d[3]; } more_t;
typedef struct { more_t m; mach_msg_trailer_t t; char room[64]; } more_in_t;
typedef struct { mach_msg_header_t h; mach_msg_body_t b; mach_msg_ool_ports_descriptor_t d; } ports_t;
typedef struct { ports_t m; mach_msg_trailer_t t; char room[64]; } ports_in_t;
typedef struct { uint64_t data, to; uint32_t send, receive; } vector_t; // mach_msg_vector_t
typedef mach_msg_return_t (*msg2_t)(void *, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

static mach_msg_ool_descriptor_t piece(addr at, size_t len, int given) {
  return (mach_msg_ool_descriptor_t){.address = (void *)(uintptr_t)at, .size = (mach_msg_size_t)len, .deallocate = given, .copy = MACH_MSG_VIRTUAL_COPY, .type = MACH_MSG_OOL_DESCRIPTOR};
}

static mach_msg_header_t header(mach_port_t p, size_t size) {
  return (mach_msg_header_t){.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, 0) | MACH_MSGH_BITS_COMPLEX, .msgh_size = (mach_msg_size_t)size, .msgh_remote_port = p, .msgh_id = 7};
}

static int is(addr at, size_t len, unsigned char byte) {
  for (size_t o = 0; o < len; o += 0x3ff) if (((unsigned char *)(uintptr_t)at)[o] != byte) return 0;
  return 1;
}

static addr filled(addr (*get)(size_t), size_t len, unsigned char byte) {
  const addr at = get(len);
  if (at) memset((void *)(uintptr_t)at, byte, len);
  return at;
}

// Send a message of a port, what is lent and n pieces that are given; receive it, give back what came. Whether all came whole.
static int sent_with(mach_port_t p, addr lent, const mach_msg_ool_descriptor_t *d, int n, unsigned char byte) {
  more_t s = {.h = header(p, sizeof s), .b = {(mach_msg_size_t)(2 + n)}, .p = {.name = p, .disposition = MACH_MSG_TYPE_COPY_SEND, .type = MACH_MSG_PORT_DESCRIPTOR}, .d = {piece(lent, 0x5000, 0)}};
  more_in_t r;
  memset(&r, 0, sizeof r);
  for (int i = 0; i < n; i++) s.d[i + 1] = d[i];
  if (mach_msg(&s.h, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof s, 0, MACH_PORT_NULL, 5000, MACH_PORT_NULL)) return 0;
  const int left = regions_beside(OURS, lent, lent + 0x8000);
  if (mach_msg(&r.m.h, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof r, p, 5000, MACH_PORT_NULL)) return 0;
  int whole = left == 0;
  for (int i = 0; i <= n; i++) {
    whole &= is((addr)(uintptr_t)r.m.d[i].address, r.m.d[i].size, i ? byte : 0x77);
    whole &= mach_vm_deallocate(SELF, (addr)(uintptr_t)r.m.d[i].address, r.m.d[i].size) == KERN_SUCCESS;
  }
  return whole;
}

typedef struct { mach_port_t p, silent; addr at; mach_msg_return_t k; atomic_int back; } wait_t;

// Send and wait for an answer that does not come, in one call.
static void *send_and_wait(void *v) {
  wait_t *w = v;
  struct { out_t m; char room[256]; } s = {.m = {.h = header(w->p, sizeof(out_t)), .b = {1}, .d = piece(w->at, 0x5000, 1)}};
  w->k = mach_msg(&s.m.h, MACH_SEND_MSG | MACH_RCV_MSG | MACH_RCV_TIMEOUT, sizeof(out_t), sizeof s, w->silent, 1500, MACH_PORT_NULL);
  w->back = 1;
  return NULL;
}

// The forms of a message that gives memory away, and what is left of each in this program's map.
static void forms(const char *name, addr (*get)(size_t)) {
  char how[64];
  const mach_port_t p = new_port();
  snprintf(how, sizeof how, "%s, two pieces of others", name);
  addr lent = filled(get, 0x5000, 0x77), a = filled(get, 0x5000, 1), b = filled(get, 0x2800, 1);
  mach_msg_ool_descriptor_t d[2] = {piece(a, 0x5000, 1), piece(b, 0x2800, 1)};
  say(how, "both went, and what was lent is whole", sent_with(p, lent, d, 2, 1) && is(lent, 0x5000, 0x77));
  snprintf(how, sizeof how, "%s, one in two parts", name);
  a = filled(get, 0x5000, 2);
  d[0] = piece(a + 0x4000, 0x1000, 1);
  d[1] = piece(a, 0x4000, 1);
  say(how, "both went, and what was lent is whole", sent_with(p, lent, d, 2, 2) && is(lent, 0x5000, 0x77));
  mach_vm_deallocate(SELF, lent, 0x5000);
  say(how, "a region of it is left", regions(OURS) != 0);

  snprintf(how, sizeof how, "%s, whole 16 KiB pages", name);
  a = get(0x5000);
  memset((void *)(uintptr_t)a, 3, 0x8000); // (as a program does that goes by 16 KiB)
  say(how, "all went and came as it should", sent(p, a, 0x8000, 3));
  say(how, "a region of it is left", regions(OURS) != 0);

  snprintf(how, sizeof how, "%s, an array of ports", name);
  a = get(0x1400);
  for (int i = 0; i < 0x500; i++) ((mach_port_t *)(uintptr_t)a)[i] = p;
  ports_t s = {.h = header(p, sizeof s), .b = {1}, .d = {.address = (void *)(uintptr_t)a, .count = 0x500, .deallocate = TRUE, .copy = MACH_MSG_VIRTUAL_COPY, .disposition = MACH_MSG_TYPE_COPY_SEND, .type = MACH_MSG_OOL_PORTS_DESCRIPTOR}};
  ports_in_t r;
  memset(&r, 0, sizeof r);
  int ok = mach_msg(&s.h, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof s, 0, MACH_PORT_NULL, 5000, MACH_PORT_NULL) == 0;
  say(how, "a region of it is left", regions(OURS) != 0);
  ok = ok && mach_msg(&r.m.h, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof r, p, 5000, MACH_PORT_NULL) == 0 && r.m.d.count == 0x500 && ((mach_port_t *)r.m.d.address)[0x4ff] == p;
  if (ok) mach_vm_deallocate(SELF, (addr)(uintptr_t)r.m.d.address, 0x1400);
  say(how, "all went and came as it should", ok);

  // A vector of one, by the call libdispatch makes.
  snprintf(how, sizeof how, "%s, a vector", name);
  const msg2_t msg2 = (msg2_t)dlsym(RTLD_DEFAULT, "mach_msg2_internal");
  a = filled(get, 0x5000, 4);
  out_t v = {.h = header(p, sizeof v), .b = {1}, .d = piece(a, 0x5000, 1)};
  const vector_t one = {(uint64_t)(uintptr_t)&v, 0, sizeof v, 0};
  // MACH64_MSG_VECTOR, MACH64_SEND_MQ_CALL
  ok = msg2 && msg2((void *)(uintptr_t)&one, MACH_SEND_MSG | 1ull << 32 | 1ull << 34, v.h.msgh_bits | 1ull << 32, p, 7ull << 32, 1, 0, 0) == 0;
  say(how, "a region of it is left", regions(OURS) != 0);
  in_t c;
  memset(&c, 0, sizeof c);
  ok = ok && mach_msg(&c.m.h, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof c, p, 5000, MACH_PORT_NULL) == 0 && is((addr)(uintptr_t)c.m.d.address, 0x5000, 4);
  if (ok) mach_vm_deallocate(SELF, (addr)(uintptr_t)c.m.d.address, 0x5000);
  say(how, "all went and came as it should", ok);

  // Sent, and an answer waited for in the same call.
  snprintf(how, sizeof how, "%s, and an answer waited for", name);
  wait_t w = {p, new_port(), filled(get, 0x5000, 5), 0, 0};
  pthread_t t;
  ok = pthread_create(&t, NULL, send_and_wait, &w) == 0;
  int went = 0;
  while (ok && !went && !w.back) went = regions(OURS) == 0 && !w.back;
  say(how, "a region of it is left meanwhile", !went);
  say(how, "it was sent, and no answer came", ok && pthread_join(t, NULL) == 0 && w.k == MACH_RCV_TIMED_OUT);
  memset(&c, 0, sizeof c);
  if (mach_msg(&c.m.h, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof c, p, 5000, MACH_PORT_NULL) == 0) mach_vm_deallocate(SELF, (addr)(uintptr_t)c.m.d.address, 0x5000);

  // Not sent: into a full queue, and then to a port that is no more.
  snprintf(how, sizeof how, "%s, a send that fails", name);
  a = filled(get, 0x5000, 6);
  int room = 0;
  for (mach_msg_return_t k = 0; k == 0 && room < 100; room += k == 0) {
    mach_msg_header_t h = header(p, sizeof h);
    h.msgh_bits &= ~MACH_MSGH_BITS_COMPLEX;
    k = mach_msg(&h, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof h, 0, MACH_PORT_NULL, 1, MACH_PORT_NULL);
  }
  v = (out_t){.h = header(p, sizeof v), .b = {1}, .d = piece(a, 0x5000, 1)};
  ok = mach_msg(&v.h, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof v, 0, MACH_PORT_NULL, 1, MACH_PORT_NULL) == MACH_SEND_TIMED_OUT;
  a = (addr)(uintptr_t)v.d.address;
  say(how, "the queue was full, the memory is whole", ok && room < 100 && is(a, 0x5000, 6));
  mach_port_mod_refs(SELF, p, MACH_PORT_RIGHT_RECEIVE, -1);
  v = (out_t){.h = header(p, sizeof v), .b = {1}, .d = piece(a, 0x5000, 1)};
  ok = mach_msg(&v.h, MACH_SEND_MSG | MACH_SEND_TIMEOUT, sizeof v, 0, MACH_PORT_NULL, 1, MACH_PORT_NULL) == MACH_SEND_INVALID_DEST;
  say(how, "no such port, the memory is whole", ok && is(a, 0x5000, 6));
  say(how, "it is freed by its length", mach_vm_deallocate(SELF, a, 0x5000) == KERN_SUCCESS);
  say(how, "a region of it is left", regions(OURS) != 0);
}

// What so many messages take, each sent to p and received: one without memory.
static uint64_t plain_messages(mach_port_t p, int times) {
  const uint64_t from = mach_absolute_time();
  for (int i = 0; i < times; i++) {
    struct { mach_msg_header_t h; mach_msg_trailer_t t; char room[64]; } m = {.h = header(p, sizeof m.h)};
    m.h.msgh_bits &= ~MACH_MSGH_BITS_COMPLEX;
    mach_msg(&m.h, MACH_SEND_MSG | MACH_RCV_MSG, sizeof m.h, sizeof m, p, 0, MACH_PORT_NULL);
  }
  return mach_absolute_time() - from;
}

// A thread that writes some of its stack and ends.
static atomic_int ended;
static void *use_stack(void *v) {
  volatile unsigned char b[0x9000];
  for (size_t i = 0; i < sizeof b; i += 0x400) b[i] = 1;
  (void)v;
  ended++;
  return NULL;
}

int main(int argc, char **argv) {
  (void)argv;
  static const struct { const char *name; addr (*get)(size_t); } gets[] = {{"vm_allocate", allocated}, {"vm_map", mapped}, {"mmap", by_mmap}};
  static const char *const ways[] = {"vm_deallocate", "munmap", "a message"};
  char how[64];
  for (int g = 0; g < 3; g++)
    for (int w = 0; w < 3; w++) {
      job_t j = {gets[g].get, w, 0, 0};
      snprintf(how, sizeof how, "%s, %s", gets[g].name, ways[w]);
      work(&j);
      say(how, "all went and came as it should", j.wrong == 0);
      say(how, "a region of it is left", regions(OURS) != 0);
    }
  for (int g = 0; g < 3; g++) forms(gets[g].name, gets[g].get);
  // One thread that fills its next buffer before it sends the last.
  {
    const mach_port_t p = new_port();
    int wrong = p == MACH_PORT_NULL;
    addr last = allocated(0x5000);
    for (int i = 0; i < 300; i++) {
      const addr next = allocated(0x5000);
      if (!last || !next) { wrong++; break; }
      memset((void *)(uintptr_t)last, i + 1, 0x5000);
      wrong += !sent(p, last, 0x5000, (unsigned char)(i + 1));
      last = next;
    }
    say("two buffers, a message", "all went and came as it should", wrong == 0);
    mach_vm_deallocate(SELF, last, 0x5000);
    say("two buffers, a message", "a region of it is left", regions(OURS) != 0);
    mach_port_mod_refs(SELF, p, MACH_PORT_RIGHT_RECEIVE, -1);
    mach_port_deallocate(SELF, p);
  }
  // Six threads at once, with memory of all three ways, given back and away by turns.
  pthread_t t[6];
  job_t js[6];
  int wrong = 0;
  for (int i = 0; i < 6; i++) {
    js[i] = (job_t){gets[i % 3].get, 3, i, 0};
    wrong += pthread_create(&t[i], NULL, work, &js[i]) != 0;
  }
  for (int i = 0; i < 6; i++) wrong += pthread_join(t[i], NULL) != 0 || js[i].wrong;
  say("six threads", "all went and came as it should", wrong == 0);
  say("six threads", "a region of it is left", regions(OURS) != 0);
  // Threads' stacks: given back by the one that joins, or by the kernel's call at the end of a detached one.
  for (int detached = 0; detached < 2; detached++) {
    const int before = regions(VM_MEMORY_STACK);
    wrong = 0;
    ended = 0;
    for (int i = 0; i < 40; i++) {
      wrong += pthread_create(&t[0], NULL, use_stack, NULL) != 0;
      wrong += (detached ? pthread_detach(t[0]) : pthread_join(t[0], NULL)) != 0;
    }
    int after = 0;
    for (int i = 0; i < 100 && (ended < 40 || (after = regions(VM_MEMORY_STACK)) > before); i++) usleep(50000);
    say(detached ? "40 detached threads" : "40 joined threads", "ran and ended", wrong == 0 && ended == 40);
    say(detached ? "40 detached threads" : "40 joined threads", "a region of their stacks is left", after > before);
    if (argc > 1) fprintf(stderr, "%s threads: regions of stacks %d before, %d after\n", detached ? "detached" : "joined", before, after);
  }
  if (argc > 1) {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    for (int live = 0; live <= 2000; live += 1000) {
      const uint64_t from = mach_absolute_time();
      allocate_more(20000);
      fprintf(stderr, "an allocation of 4 KiB and its free, with %d others there: %llu ns\n", live, (mach_absolute_time() - from) * tb.numer / tb.denom / 20000);
      for (int i = 0; i < 1000; i++) allocated(0x1000);
    }
    const mach_port_t p = new_port();
    const uint64_t plain = plain_messages(p, 20000), from = mach_absolute_time();
    for (int i = 0; i < 20000; i++) sent(p, filled(allocated, 0x1000, 1), 0x1000, 1);
    const uint64_t away = mach_absolute_time() - from;
    fprintf(stderr, "a plain message, sent and received: %llu ns\n", plain * tb.numer / tb.denom / 20000);
    fprintf(stderr, "an allocation of 4 KiB, sent away, received and freed: %llu ns\n", away * tb.numer / tb.denom / 20000);
  }
  puts("end");
  return 0;
}
