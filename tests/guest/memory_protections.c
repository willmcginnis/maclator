// What a program is told of its memory's protection, by every call that tells it. Prints one line a question. Run it natively on an
// Apple silicon Mac and under the engine: the lines must be the same (tests/check_memory_protections.py).
#include <libproc.h>
#include <mach-o/loader.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define PG 0x4000ull
#define SELF mach_task_self()

extern const struct mach_header_64 _mh_execute_header;
__attribute__((noinline, aligned(16))) static int forty_two(void) { return 42; }
static int data = 1;

static mach_vm_address_t page(const void *p) { return (mach_vm_address_t)(uintptr_t)p & ~(PG - 1); }

// The region that holds `at`, by mach_vm_region; whether the two other ways to ask say the same; where `sized`, how far into it `at`
// is and its size.
static void region(const char *name, mach_vm_address_t at, int sized) {
  mach_vm_address_t a = at, r = at;
  mach_vm_size_t n = 0, rn = 0;
  vm_region_basic_info_data_64_t b;
  vm_region_submap_info_data_64_t s;
  mach_msg_type_number_t c = VM_REGION_BASIC_INFO_COUNT_64, rc = VM_REGION_SUBMAP_INFO_COUNT_64;
  mach_port_t object = MACH_PORT_NULL;
  natural_t depth = 0;
  struct proc_regioninfo p;
  kern_return_t kr = mach_vm_region(SELF, &a, &n, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&b, &c, &object);
  if (kr != KERN_SUCCESS || a > at) { printf("%-28s none\n", name); return; }
  kr = mach_vm_region_recurse(SELF, &r, &rn, &depth, (vm_region_recurse_info_t)&s, &rc);
  int got = proc_pidinfo(getpid(), PROC_PIDREGIONINFO, at, &p, sizeof p);
  int same = kr == KERN_SUCCESS && r == a && rn == n && s.protection == b.protection && s.max_protection == b.max_protection;
  int same_too = got == sizeof p && p.pri_address == a && p.pri_size == n && (int)p.pri_protection == b.protection && (int)p.pri_max_protection == b.max_protection;
  printf("%-28s cur=%d max=%d recurse=%s proc_pidinfo=%s", name, b.protection, b.max_protection, same ? "same" : "OTHER", same_too ? "same" : "OTHER");
  if (sized) printf(" from=%#llx size=%#llx", at - a, n);
  puts("");
}

static mach_vm_address_t remap(const char *name, mach_vm_address_t from, boolean_t copy) {
  mach_vm_address_t at = 0;
  vm_prot_t cur = 0, max = 0;
  kern_return_t kr = mach_vm_remap(SELF, &at, PG, 0, VM_FLAGS_ANYWHERE, SELF, from, copy, &cur, &max, VM_INHERIT_SHARE);
  printf("%-28s kr=%d cur=%d max=%d\n", name, kr, cur, max);
  return kr == KERN_SUCCESS ? at : 0;
}

static void remap_new(const char *name, mach_vm_address_t from, vm_prot_t want) {
  mach_vm_address_t at = 0;
  vm_prot_t cur = want, max = want;
  kern_return_t kr = mach_vm_remap_new(SELF, &at, PG, 0, VM_FLAGS_ANYWHERE, SELF, from, FALSE, &cur, &max, VM_INHERIT_SHARE);
  if (kr != KERN_SUCCESS) { printf("%-28s kr=%d\n", name, kr); return; }
  printf("%-28s kr=0 cur=%d max=%d\n", name, cur, max);
  region("  the region", at, 0);
}

static void entry(const char *name, mach_vm_address_t from, vm_prot_t want) {
  memory_object_size_t n = PG;
  mach_port_t e = MACH_PORT_NULL;
  kern_return_t kr = mach_make_memory_entry_64(SELF, &n, from, want, &e, MACH_PORT_NULL);
  printf("%-28s kr=%d\n", name, kr);
  if (kr != KERN_SUCCESS) return;
  mach_vm_address_t at = 0;
  kr = mach_vm_map(SELF, &at, PG, 0, VM_FLAGS_ANYWHERE, e, 0, FALSE, want, want, VM_INHERIT_SHARE);
  printf("%-28s kr=%d\n", "  its map", kr);
  if (kr == KERN_SUCCESS) region("  the region", at, 0);
}

int main(void) {
  mach_vm_address_t text = page(&_mh_execute_header), code = page((void *)forty_two);
  data++;

  region("own code", text, 1);
  region("own data", page(&data), 0);
  // (A library's code lies in the shared cache: natively a piece of the shared region, which the three calls tell in their own ways, and
  // a mapping like any other under the engine. Only its remap is compared.)

  mach_vm_address_t at = remap("remap of own code", code, FALSE);
  if (at) {
    region("  the region", at, 0);
    printf("%-28s %d\n", "  called there", ((int (*)(void))(uintptr_t)(at + ((uintptr_t)forty_two & (PG - 1))))());
  }
  remap("remap copy of own code", code, TRUE);
  remap("remap of a library's code", page((void *)puts), FALSE);
  remap("remap of own data", page(&data), FALSE);
  remap_new("remap_new, read and execute", code, VM_PROT_READ | VM_PROT_EXECUTE);
  remap_new("remap_new, read", code, VM_PROT_READ);
  remap_new("remap_new of data, execute", page(&data), VM_PROT_READ | VM_PROT_EXECUTE);
  entry("entry of own code", code, VM_PROT_READ | VM_PROT_EXECUTE);
  entry("entry of data, execute", page(&data), VM_PROT_READ | VM_PROT_EXECUTE);

  // Four pages, the outer ones with no access, so that no neighbour is part of the region.
  char *f = mmap(NULL, 4 * PG, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0);
  mach_vm_address_t m = (mach_vm_address_t)(uintptr_t)f + PG;
  printf("%-28s %d\n", "mprotect, read and write", mprotect(f + PG, 2 * PG, PROT_READ | PROT_WRITE));
  region("  the region", m, 1);
  printf("%-28s %d\n", "mprotect, read and execute", mprotect(f + PG, 2 * PG, PROT_READ | PROT_EXEC));
  region("  the region", m, 1);
  printf("%-28s %d\n", "mprotect, half to read", mprotect(f + 2 * PG, PG, PROT_READ));
  region("  the first half", m, 1);
  region("  the second half", m + PG, 1);
  printf("%-28s %d\n", "mprotect, execute alone", mprotect(f + PG, PG, PROT_EXEC));
  region("  the region", m, 1);
  printf("%-28s %d\n", "mach_vm_protect, execute", mach_vm_protect(SELF, m, 2 * PG, FALSE, VM_PROT_READ | VM_PROT_EXECUTE));
  region("  the first half", m, 0);
  region("  the second half", m + PG, 0);
  printf("%-28s %d\n", "the maximum, to read", mach_vm_protect(SELF, m, PG, TRUE, VM_PROT_READ));
  region("  the region", m, 1);
  printf("%-28s %d\n", "munmap", munmap(f + 2 * PG, PG));
  region("  the region", m + PG, 0);
  void *over = mmap(f + 2 * PG, PG, PROT_READ, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0);
  printf("%-28s %d\n", "mmap there, read", over == f + 2 * PG);
  region("  the region", m + PG, 0);
  void *j = mmap(NULL, PG, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_ANON | MAP_PRIVATE | MAP_JIT, -1, 0);
  printf("%-28s %d\n", "mmap, MAP_JIT", j != MAP_FAILED);
  if (j != MAP_FAILED) region("  the region", page(j), 0);
  puts("end");
  return 0;
}
