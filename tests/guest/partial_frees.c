// Memory given back in parts, by the page size the program is told: what it did not give back must stay, with what is in it, and
// nothing may be left once all is. SkyLight and CoreGraphics give a part back so. Prints one line a question and reads by the kernel,
// so a part that is gone is a "no" and no crash. Run it natively on an Apple silicon Mac and under the engine: the lines must be the
// same (tests/check_memory_protections.py), though natively a page is 16 KiB and under the engine the program may be told 4 KiB.
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#define SELF mach_task_self()
#define PG 0x4000ull  // what an Apple silicon kernel gives at the least
#define TAG VM_MAKE_TAG(VM_MEMORY_COREGRAPHICS)

typedef mach_vm_address_t addr;

// Whether [at, at + len) can be read and holds `byte` all through.
static int holds(addr at, size_t len, unsigned char byte) {
  static unsigned char b[2 * PG];
  mach_vm_size_t got = 0;
  if (len > sizeof b || mach_vm_read_overwrite(SELF, at, len, (addr)(uintptr_t)b, &got) != KERN_SUCCESS || got != len) return 0;
  for (size_t i = 0; i < len; i++)
    if (b[i] != byte) return 0;
  return 1;
}

// Whether any 4 KiB of [at, at + len) begins with `byte` still. (Not whether it can be read: where the host is Rosetta 2, that may put
// memory of its own in the place of what is gone.)
static int any(addr at, size_t len, unsigned char byte) {
  unsigned char c;
  mach_vm_size_t got;
  for (size_t i = 0; i < len; i += 0x1000)
    if (mach_vm_read_overwrite(SELF, at + i, 1, (addr)(uintptr_t)&c, &got) == KERN_SUCCESS && c == byte) return 1;
  return 0;
}

static void say(const char *how, const char *what, int yes) { printf("%-20s %-50s %s\n", how, what, yes ? "yes" : "no"); }

static addr allocated(size_t len) {
  addr at = 0;
  return mach_vm_allocate(SELF, &at, len, VM_FLAGS_ANYWHERE | TAG) == KERN_SUCCESS ? at : 0;
}

static addr mapped(size_t len) {
  addr at = 0;
  return mach_vm_map(SELF, &at, len, 0, VM_FLAGS_ANYWHERE | TAG, MEMORY_OBJECT_NULL, 0, FALSE, VM_PROT_DEFAULT, VM_PROT_ALL, VM_INHERIT_DEFAULT) == KERN_SUCCESS ? at : 0;
}

static int by_mach(addr at, size_t len) { return mach_vm_deallocate(SELF, at, len) == KERN_SUCCESS; }
static int by_munmap(addr at, size_t len) { return munmap((void *)(uintptr_t)at, len) == 0; }

static void parts(const char *how, addr (*get)(size_t), int (*give)(addr, size_t)) {
  const size_t n = vm_page_size;
  // The second page first, as SkyLight and CoreGraphics do with what they did not fill, then the first is read.
  addr at = get(2 * n);
  say(how, "two pages are given", at != 0);
  if (!at) return;
  memset((void *)(uintptr_t)at, 0x11, n);
  memset((void *)(uintptr_t)(at + n), 0x22, n);
  say(how, "the second is given back", give(at + n, n));
  say(how, "the first is there, with what was in it", holds(at, n, 0x11));
  say(how, "the second is there", any(at + n, n, 0x22));
  say(how, "the first is given back", give(at, n));
  say(how, "anything of the first is left", any(at, n, 0x11));
  // The other way round, and the middle one of three.
  at = get(3 * n);
  if (!at) { say(how, "three pages are given", 0); return; }
  memset((void *)(uintptr_t)at, 0x11, 3 * n);
  say(how, "the middle one of three is given back", give(at + n, n));
  say(how, "the outer two are there", holds(at, n, 0x11) && holds(at + 2 * n, n, 0x11));
  say(how, "the first is given back", give(at, n));
  say(how, "the last is there", holds(at + 2 * n, n, 0x11));
  say(how, "the last is given back", give(at + 2 * n, n));
  say(how, "anything of the three is left", any(at, 3 * n, 0x11));
}

int main(void) {
  parts("vm_allocate, mach", allocated, by_mach);
  parts("vm_allocate, munmap", allocated, by_munmap);
  parts("vm_map, mach", mapped, by_mach);

  // Less than a page asked for: an Apple silicon kernel gives 16 KiB, all of it to use, and takes all of it back.
  addr at = allocated(1);
  say("one byte", "is given", at != 0);
  const int whole = holds(at, PG, 0);
  say("one byte", "16 KiB can be used", whole);
  memset((void *)(uintptr_t)at, 0x33, whole ? PG : 1);
  say("one byte", "is given back", by_mach(at, 1));
  say("one byte", "anything of the 16 KiB is left", any(at, PG, 0x33));

  // A page between two guard pages, freed in one piece from the first guard, as SkyLight makes and frees it.
  const size_t n = vm_page_size;
  at = allocated(3 * n);
  memset((void *)(uintptr_t)at, 0x44, 3 * n);
  say("guard pages", "are made", mach_vm_protect(SELF, at, n, FALSE, VM_PROT_NONE) == KERN_SUCCESS && mach_vm_protect(SELF, at + 2 * n, n, FALSE, VM_PROT_NONE) == KERN_SUCCESS);
  say("guard pages", "the page between them is there", holds(at + n, n, 0x44));
  say("guard pages", "either can be read", any(at, n, 0x44) || any(at + 2 * n, n, 0x44));
  say("guard pages", "all three are given back", by_mach(at, 3 * n));
  say("guard pages", "anything is left", any(at, 3 * n, 0x44));
  puts("end");
  return 0;
}
