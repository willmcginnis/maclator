// Memory a program gives back, or gives away in a message, by the length it asked for: nothing of it may be left in the program's map,
// for what is left keeps all of it in the system's memory. The lengths are no multiple of 16 KiB, as a program told that a page is 4 KiB
// asks for them, and what is counted are the regions with a tag of this program's own (mach_vm_region), once some memory more has been
// allocated: under the engine what a message leaves goes only then, and of what mach_vm_map or mmap placed it leaves the rest of the
// last 16 KiB page for good, where a Mac leaves nothing: that is asked in words that are true of both. Prints one line a question; run it natively on an Apple silicon Mac
// and under the engine, the lines must be the same (tests/check_memory_protections.py). With an argument it says on the error output what
// an allocation takes, too.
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
#define SENT_MAPPED (VM_MEMORY_APPLICATION_SPECIFIC_1 + 2)

typedef mach_vm_address_t addr;
static int mine = OURS; // the tag of what is allocated to be given back
typedef struct { mach_msg_header_t h; mach_msg_body_t b; mach_msg_ool_descriptor_t d; } out_t;
typedef struct { out_t m; mach_msg_trailer_t t; char room[64]; } in_t;

static void say(const char *how, const char *what, int yes) { printf("%-34s %-44s %s\n", how, what, yes ? "yes" : "no"); fflush(stdout); }

// How many regions have the tag.
static int regions(unsigned tag) {
  addr a = 0;
  mach_vm_size_t n = 0;
  int c = 0;
  for (;; a += n) {
    vm_region_extended_info_data_t i;
    mach_msg_type_number_t k = VM_REGION_EXTENDED_INFO_COUNT;
    mach_port_t o = MACH_PORT_NULL;
    if (mach_vm_region(SELF, &a, &n, VM_REGION_EXTENDED_INFO, (vm_region_info_t)&i, &k, &o) != KERN_SUCCESS) return c;
    c += i.user_tag == tag;
  }
}

static addr allocated(size_t len) {
  addr at = 0;
  return mach_vm_allocate(SELF, &at, len, VM_FLAGS_ANYWHERE | VM_MAKE_TAG(mine)) == KERN_SUCCESS ? at : 0;
}

static addr mapped(size_t len) {
  addr at = 0;
  return mach_vm_map(SELF, &at, len, 0, VM_FLAGS_ANYWHERE | VM_MAKE_TAG(mine), MEMORY_OBJECT_NULL, 0, FALSE, VM_PROT_DEFAULT, VM_PROT_ALL, VM_INHERIT_DEFAULT) == KERN_SUCCESS ? at : 0;
}

static addr by_mmap(size_t len) {
  void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, VM_MAKE_TAG(mine), 0);
  return p == MAP_FAILED ? 0 : (addr)(uintptr_t)p;
}

// Allocate and free, so that what a message left is looked at: in turn, by one allocation in eight here.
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

typedef struct { addr (*get)(size_t); int way, seed, wrong; } job_t; // way: 0 freed by mach_vm_deallocate, 1 by munmap, 2 sent, 3 by turns, 4 by turns and not sent

// Rounds of: two allocations, both written; one goes, the other must have kept what was in it; then that goes too.
static void *work(void *v) {
  job_t *j = v;
  static const size_t lens[] = {0x1000, 0x5000, 0x2800, 0x41000, 0xf000};
  const mach_port_t p = new_port();
  j->wrong = p == MACH_PORT_NULL;
  for (int i = 0; i < 60; i++) {
    const size_t len = lens[(i + j->seed) % 5];
    const unsigned char one = (unsigned char)(i + 1), two = (unsigned char)(i + 101);
    const int way = j->way >= 3 ? (i + j->seed) % (j->way == 3 ? 3 : 2) : j->way;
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
      const int sent_mapped = g != 0 && w == 2;
      snprintf(how, sizeof how, "%s, %s", gets[g].name, ways[w]);
      if (sent_mapped) mine = SENT_MAPPED + g;
      work(&j);
      mine = OURS;
      say(how, "all went and came as it should", j.wrong == 0);
      allocate_more(8000);
      if (sent_mapped) say(how, "more than one region of each is left", regions(SENT_MAPPED + g) > 120); // (60 rounds of two)
      else say(how, "a region of it is left", regions(OURS) != 0);
    }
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
    say("two buffers, a message", "more than 100 regions of them are left", regions(OURS) > 100); // (before anything else is allocated)
    mach_vm_deallocate(SELF, last, 0x5000);
    allocate_more(8000);
    say("two buffers, a message", "a region of it is left", regions(OURS) != 0);
    mach_port_mod_refs(SELF, p, MACH_PORT_RIGHT_RECEIVE, -1);
    mach_port_deallocate(SELF, p);
  }
  // Six threads at once, with memory of all three ways, given back and, what vm_allocate placed, away by turns.
  pthread_t t[6];
  job_t js[6];
  int wrong = 0;
  for (int i = 0; i < 6; i++) {
    js[i] = (job_t){gets[i % 3].get, i % 3 ? 4 : 3, i, 0};
    wrong += pthread_create(&t[i], NULL, work, &js[i]) != 0;
  }
  for (int i = 0; i < 6; i++) wrong += pthread_join(t[i], NULL) != 0 || js[i].wrong;
  say("six threads", "all went and came as it should", wrong == 0);
  allocate_more(8000);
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
  }
  puts("end");
  return 0;
}
