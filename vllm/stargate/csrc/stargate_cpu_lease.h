/* Stargate CPU core lease (plan D8) — shared by tce and fne. Header-only C11 / C++ (GCC/Clang __atomic).
 *
 * One shared-memory region, /dev/shm/stargate-cpu-lease, arbitrates the shared cores (8-63 and their SMT
 * siblings 72-127; cores 0-7 = host CCD are never leased) between CPU engines so that two spinning worker
 * pools never overlap on a physical core, each engine gets every shared core when it runs alone, and the
 * split re-forms within one step when an engine starts or stops.
 *
 * Engine protocol (all calls are cheap: one short spin-locked critical section, < 1 us):
 *   slot = scl_register(r, "tce")                         once
 *   at every step boundary:
 *     held = scl_begin_step(r, slot, SCL_BW or SCL_COMPUTE or both, want_per_ccd)
 *       -> run the step ONLY on workers whose logical CPU is in `held`; the others futex-sleep
 *     scl_end_step(r, slot)                               when the step's workers are done
 *   scl_idle(r, slot)                                      when the engine has no queued work (releases all)
 *   scl_unregister(r, slot)                                at exit (a dead holder is reclaimed anyway)
 *
 * Arbitration (scl_arbitrate, run inside every begin_step / idle / register under the lock):
 *   - live slots: pid alive (kill(pid, 0) and the same /proc start time) — a dead holder's slot is freed;
 *   - active = state ACTIVE and (in a step, or ended its last step < idle_grace_ns ago);
 *   - one active engine: target = every shared CPU;
 *   - several: cores are leased per CCD with a per-CCD link budget (D8 "Placement within a lease"): on EVERY
 *     shared CCD, a bandwidth-only engine (SCL_BW: decode, fne cold experts) gets want_per_ccd cores
 *     (default link_budget = 3) and compute engines (SCL_COMPUTE: prefill, embedding, diffusion) split the
 *     rest; equal demand splits each CCD evenly. SMT siblings follow their physical core.
 *   - held = target minus every other engine's current held set: cores move only at the holder's own step
 *     boundary, so they are never used by two engines at once. A begin_step whose held set would be empty
 *     waits (sched_yield) until the other engine's next boundary releases its share.
 */
#ifndef STARGATE_CPU_LEASE_H
#define STARGATE_CPU_LEASE_H

#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SCL_PATH "/dev/shm/stargate-cpu-lease"
#define SCL_MAGIC 0x314C4353u /* "SCL1" */
#define SCL_VERSION 1u
#define SCL_SLOTS 8
#define SCL_NCPU 128
#define SCL_NPHYS 64
#define SCL_CCD 8

enum { SCL_FREE = 0, SCL_IDLE = 1, SCL_ACTIVE = 2 };
enum { SCL_BW = 1u, SCL_COMPUTE = 2u };

typedef struct {
  uint64_t w[2]; /* logical CPUs 0..127 */
} scl_mask;

typedef struct {
  int32_t pid;            /* 0 = free */
  uint32_t state;         /* SCL_FREE / SCL_IDLE / SCL_ACTIVE */
  uint64_t start_time;    /* /proc/<pid>/stat starttime: pid-reuse guard */
  char name[16];
  uint32_t demand;        /* SCL_BW | SCL_COMPUTE */
  uint32_t want_per_ccd;  /* bandwidth engines: cores per CCD wanted (0 = link_budget) */
  uint32_t in_step;       /* 1 between begin_step and end_step */
  uint32_t _r0;
  uint64_t end_ns;        /* CLOCK_MONOTONIC of the last end_step */
  uint64_t target[2];     /* arbiter's lease */
  uint64_t held[2];       /* CPUs the engine is running on (subset of target, disjoint from other helds) */
  uint64_t steps;         /* begin_step count */
  uint64_t waits;         /* begin_steps that had to wait for a release */
  uint8_t _pad[24];
} scl_slot; /* 128 bytes */
typedef char scl_slot_size_check[sizeof(scl_slot) == 128 ? 1 : -1];

typedef struct {
  uint32_t magic;
  uint32_t version;
  int32_t lock;           /* 0 free, else holder pid */
  uint32_t link_budget;   /* default cores per CCD of a bandwidth engine when sharing */
  uint64_t epoch;         /* bumped when any target changes */
  uint64_t shared[2];     /* leasable CPUs */
  uint64_t idle_grace_ns; /* an engine that ended its last step longer ago than this counts as idle */
  uint64_t _r[3];
  scl_slot slot[SCL_SLOTS];
} scl_region;

/* ------------------------------------------------------------------ helpers */
static inline uint64_t scl_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static inline int scl_mask_has(const uint64_t* m, int cpu) { return (int)((m[cpu >> 6] >> (cpu & 63)) & 1u); }
static inline void scl_mask_set(uint64_t* m, int cpu) { m[cpu >> 6] |= 1ull << (cpu & 63); }
static inline int scl_mask_count(const uint64_t* m) { return __builtin_popcountll(m[0]) + __builtin_popcountll(m[1]); }
static inline scl_mask scl_mask_load(const uint64_t* m) {
  scl_mask r;
  r.w[0] = __atomic_load_n(&m[0], __ATOMIC_ACQUIRE);
  r.w[1] = __atomic_load_n(&m[1], __ATOMIC_ACQUIRE);
  return r;
}
static inline void scl_mask_store(uint64_t* m, uint64_t a, uint64_t b) {
  __atomic_store_n(&m[0], a, __ATOMIC_RELEASE);
  __atomic_store_n(&m[1], b, __ATOMIC_RELEASE);
}

static inline uint64_t scl_proc_start_time(int pid) {
  char path[64], buf[1024];
  snprintf(path, sizeof path, "/proc/%d/stat", pid);
  int fd = open(path, O_RDONLY);
  if (fd < 0) return 0;
  ssize_t n = read(fd, buf, sizeof buf - 1);
  close(fd);
  if (n <= 0) return 0;
  buf[n] = 0;
  const char* p = strrchr(buf, ')'); /* comm may contain spaces */
  if (!p) return 0;
  if (p[1] == ' ' && (p[2] == 'Z' || p[2] == 'X')) return 0; /* zombie / dead: not a live holder */
  int field = 2;
  unsigned long long v = 0;
  for (; *p && field < 22; ++p)
    if (*p == ' ') ++field;
  if (field == 22) sscanf(p, "%llu", &v);
  return (uint64_t)v;
}
static inline int scl_pid_alive(int pid, uint64_t start_time) {
  if (pid <= 0) return 0;
  if (kill(pid, 0) != 0 && errno == ESRCH) return 0;
  if (scl_proc_start_time(pid) != start_time) return 0; /* exited (zombie) or pid reused */
  return 1;
}

static inline void scl_lock(scl_region* r) {
  const int32_t me = (int32_t)getpid();
  uint64_t t0 = 0;
  for (unsigned spin = 0;; ++spin) {
    int32_t expect = 0;
    if (__atomic_compare_exchange_n(&r->lock, &expect, me, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return;
    if ((spin & 1023u) == 1023u) {
      /* holder died inside the critical section: steal after 5 ms */
      if (!t0) t0 = scl_now_ns();
      else if (scl_now_ns() - t0 > 5000000ull && expect != 0 && kill(expect, 0) != 0 && errno == ESRCH) {
        __atomic_compare_exchange_n(&r->lock, &expect, 0, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        t0 = 0;
      }
      sched_yield();
    }
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
  }
}
static inline void scl_unlock(scl_region* r) { __atomic_store_n(&r->lock, 0, __ATOMIC_RELEASE); }

/* ------------------------------------------------------------------ region */
static inline void scl_default_shared(uint64_t* m) {
  m[0] = m[1] = 0;
  for (int c = 8; c < 64; ++c) { scl_mask_set(m, c); scl_mask_set(m, c + 64); }
}

/* Open (create on first use) the region at `path` (NULL = SCL_PATH). Returns NULL on failure. */
static inline scl_region* scl_open_path(const char* path) {
  if (!path) path = SCL_PATH;
  int fd = open(path, O_RDWR | O_CREAT, 0666);
  if (fd < 0) return NULL;
  fchmod(fd, 0666);
  struct stat st;
  if (fstat(fd, &st) != 0) { close(fd); return NULL; }
  if ((size_t)st.st_size < sizeof(scl_region) && ftruncate(fd, sizeof(scl_region)) != 0) { close(fd); return NULL; }
  void* p = mmap(NULL, sizeof(scl_region), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return NULL;
  scl_region* r = (scl_region*)p;
  /* first opener initialises: magic 0 -> 1 (initialising) -> SCL_MAGIC */
  uint32_t m = 0;
  if (__atomic_compare_exchange_n(&r->magic, &m, 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    r->version = SCL_VERSION;
    r->link_budget = 3;
    r->idle_grace_ns = 2000000ull; /* 2 ms */
    scl_default_shared(r->shared);
    __atomic_store_n(&r->magic, SCL_MAGIC, __ATOMIC_RELEASE);
  } else {
    while (__atomic_load_n(&r->magic, __ATOMIC_ACQUIRE) == 1u) sched_yield();
  }
  if (r->magic != SCL_MAGIC || r->version != SCL_VERSION) { munmap(p, sizeof(scl_region)); return NULL; }
  return r;
}
static inline scl_region* scl_open(void) { return scl_open_path(NULL); }
static inline void scl_close(scl_region* r) { if (r) munmap(r, sizeof(scl_region)); }

/* ------------------------------------------------------------------ arbitration (lock held) */
static inline int scl_slot_active(const scl_region* r, const scl_slot* s, uint64_t now) {
  if (s->state != SCL_ACTIVE) return 0;
  if (s->in_step) return 1;
  /* end_ns is written lock-free by scl_end_step and may be newer than `now` */
  const uint64_t e = __atomic_load_n(&s->end_ns, __ATOMIC_ACQUIRE);
  return e >= now || now - e < r->idle_grace_ns;
}

static inline int scl_pid_alive_cached(int slot_idx, int pid, uint64_t start_time, uint64_t now) {
  static __thread int32_t c_pid[SCL_SLOTS];
  static __thread uint64_t c_start[SCL_SLOTS];
  static __thread uint64_t c_ns[SCL_SLOTS];
  if (c_pid[slot_idx] == pid && c_start[slot_idx] == start_time && now >= c_ns[slot_idx] &&
      (now - c_ns[slot_idx]) < 50000000ull) {
    return 1;
  }
  const int alive = scl_pid_alive(pid, start_time);
  if (alive) {
    c_pid[slot_idx] = pid;
    c_start[slot_idx] = start_time;
    c_ns[slot_idx] = now;
  } else {
    c_pid[slot_idx] = 0;
  }
  return alive;
}

static inline void scl_arbitrate_ex(scl_region* r, int fast_liveness) {
  const uint64_t now = scl_now_ns();
  int act[SCL_SLOTS], na = 0;
  for (int i = 0; i < SCL_SLOTS; ++i) {
    scl_slot* s = &r->slot[i];
    if (s->pid) {
      const int alive = fast_liveness ? scl_pid_alive_cached(i, s->pid, s->start_time, now)
                                      : scl_pid_alive(s->pid, s->start_time);
      if (!alive) { /* reclaim a dead holder */
        memset(s, 0, sizeof *s);
        continue;
      }
    }
    if (s->pid && scl_slot_active(r, s, now)) act[na++] = i;
  }
  uint64_t tgt[SCL_SLOTS][2];
  memset(tgt, 0, sizeof tgt);
  if (na == 1) {
    tgt[act[0]][0] = r->shared[0];
    tgt[act[0]][1] = r->shared[1];
  } else if (na > 1) {
    /* per-CCD core counts: bandwidth-only engines take their link budget, the rest split what remains */
    int cnt[SCL_SLOTS], nbw = 0, nco = 0;
    for (int j = 0; j < na; ++j) {
      const scl_slot* s = &r->slot[act[j]];
      if (s->demand == SCL_BW) ++nbw; else ++nco;
    }
    int left = SCL_CCD;
    for (int j = 0; j < na; ++j) {
      const scl_slot* s = &r->slot[act[j]];
      cnt[j] = 0;
      if (s->demand == SCL_BW && nco > 0) {
        int want = (int)(s->want_per_ccd ? s->want_per_ccd : r->link_budget);
        const int cap = (SCL_CCD - nco) / nbw; /* leave >= 1 core per CCD to each compute engine */
        if (want > cap) want = cap;
        if (want < 1) want = 1;
        cnt[j] = want;
        left -= want;
      }
    }
    const int nrest = nco > 0 ? nco : nbw;
    int k = 0;
    for (int j = 0; j < na; ++j) {
      const scl_slot* s = &r->slot[act[j]];
      if (nco > 0 && s->demand == SCL_BW) continue;
      cnt[j] = left / nrest + (k < left % nrest ? 1 : 0);
      ++k;
    }
    for (int ccd = 0; ccd < SCL_NPHYS / SCL_CCD; ++ccd) {
      int phys[SCL_CCD], np = 0;
      for (int c = ccd * SCL_CCD; c < (ccd + 1) * SCL_CCD; ++c)
        if (scl_mask_has(r->shared, c)) phys[np++] = c;
      if (!np) continue;
      int pos = 0;
      for (int j = 0; j < na; ++j) {
        int n = cnt[j] * np / SCL_CCD; /* scale when a CCD is partly shared */
        if (n < 1 && pos < np) n = 1;
        for (int t = 0; t < n && pos < np; ++t, ++pos) {
          const int c = phys[pos];
          scl_mask_set(tgt[act[j]], c);
          if (scl_mask_has(r->shared, c + SCL_NPHYS)) scl_mask_set(tgt[act[j]], c + SCL_NPHYS);
        }
      }
    }
  }
  int changed = 0;
  for (int i = 0; i < SCL_SLOTS; ++i) {
    scl_slot* s = &r->slot[i];
    if (s->target[0] != tgt[i][0] || s->target[1] != tgt[i][1]) {
      scl_mask_store(s->target, tgt[i][0], tgt[i][1]);
      changed = 1;
    }
    /* an inactive slot that is not inside a step releases what it holds */
    if (!s->in_step && (tgt[i][0] | tgt[i][1]) == 0 && (s->held[0] | s->held[1])) scl_mask_store(s->held, 0, 0);
  }
  if (changed) __atomic_add_fetch(&r->epoch, 1, __ATOMIC_ACQ_REL);
}

static inline void scl_arbitrate(scl_region* r) { scl_arbitrate_ex(r, 0); }

/* ------------------------------------------------------------------ engine API */
static inline int scl_register(scl_region* r, const char* name) {
  scl_lock(r);
  scl_arbitrate(r); /* frees dead slots */
  int idx = -1;
  for (int i = 0; i < SCL_SLOTS; ++i)
    if (r->slot[i].pid == 0) { idx = i; break; }
  if (idx >= 0) {
    scl_slot* s = &r->slot[idx];
    memset(s, 0, sizeof *s);
    s->pid = (int32_t)getpid();
    s->start_time = scl_proc_start_time(s->pid);
    strncpy(s->name, name ? name : "?", sizeof s->name - 1);
    s->state = SCL_IDLE;
  }
  scl_unlock(r);
  return idx;
}

static inline void scl_unregister(scl_region* r, int slot) {
  if (slot < 0) return;
  scl_lock(r);
  memset(&r->slot[slot], 0, sizeof r->slot[slot]);
  scl_arbitrate(r);
  scl_unlock(r);
}

/* Start a step: returns the CPUs this engine may run on for the step (never empty: waits if needed).
 * keep (may be NULL): CPUs of this slot's current held set that must stay held even if the new target drops
 * them (an engine with two pools sharing one slot keeps the cores its other pool is still running on).
 * The result may be non-empty only because of `keep`: a pool must intersect it with its own CPUs and call
 * again (after sched_yield) while that intersection is empty (fne's cpu_lease_client does this). */
static inline scl_mask scl_begin_step_keep(scl_region* r, int slot, uint32_t demand, uint32_t want_per_ccd,
                                           const uint64_t* keep) {
  scl_mask out;
  int waited = 0;
  for (;;) {
    scl_lock(r);
    scl_slot* s = &r->slot[slot];
    s->state = SCL_ACTIVE;
    s->demand = demand ? demand : (uint32_t)SCL_BW;
    s->want_per_ccd = want_per_ccd;
    s->in_step = 1;
    scl_arbitrate_ex(r, 1);
    uint64_t other[2] = {0, 0};
    for (int i = 0; i < SCL_SLOTS; ++i)
      if (i != slot && r->slot[i].pid) { other[0] |= r->slot[i].held[0]; other[1] |= r->slot[i].held[1]; }
    out.w[0] = s->target[0] & ~other[0];
    out.w[1] = s->target[1] & ~other[1];
    if (keep) {
      out.w[0] |= keep[0] & s->held[0];
      out.w[1] |= keep[1] & s->held[1];
    }
    if (out.w[0] | out.w[1]) {
      scl_mask_store(s->held, out.w[0], out.w[1]);
      s->steps++;
      if (waited) s->waits++;
      scl_unlock(r);
      return out;
    }
    scl_mask_store(s->held, keep ? keep[0] & s->held[0] : 0, keep ? keep[1] & s->held[1] : 0);
    s->in_step = 0; /* not running yet: do not count as inside a step while waiting */
    s->end_ns = scl_now_ns();
    scl_unlock(r);
    waited = 1;
    sched_yield();
  }
}

static inline scl_mask scl_begin_step(scl_region* r, int slot, uint32_t demand, uint32_t want_per_ccd) {
  return scl_begin_step_keep(r, slot, demand, want_per_ccd, NULL);
}

/* Variant for multi-rank peer processes sharing /dev/shm/stargate-cpu-lease: when this rank is the sole
 * active slot (e.g. peer rank was in GPU attention/NVLink > idle_grace_ns during prefill), clamp `held`
 * to this slot's peer-ordered slice of each CCD so the peer rank never serializes on arrival. */
static inline scl_mask scl_begin_step_peer_aware(scl_region* r, int slot, uint32_t demand, uint32_t want_per_ccd,
                                                 const char* peer_prefix) {
  scl_mask out;
  int waited = 0;
  const size_t pfx_len = peer_prefix ? strlen(peer_prefix) : 0;
  for (;;) {
    scl_lock(r);
    scl_slot* s = &r->slot[slot];
    s->state = SCL_ACTIVE;
    s->demand = demand ? demand : (uint32_t)SCL_BW;
    s->want_per_ccd = want_per_ccd;
    s->in_step = 1;
    scl_arbitrate_ex(r, 1);
    uint64_t other[2] = {0, 0};
    int n_other_active = 0;
    int n_peers = 0, my_peer_idx = 0;
    for (int i = 0; i < SCL_SLOTS; ++i) {
      if (!r->slot[i].pid) continue;
      if (pfx_len && strncmp(r->slot[i].name, peer_prefix, pfx_len) == 0) {
        if (i < slot) ++my_peer_idx;
        ++n_peers;
      }
      if (i != slot) {
        other[0] |= r->slot[i].held[0];
        other[1] |= r->slot[i].held[1];
        if (r->slot[i].target[0] | r->slot[i].target[1]) ++n_other_active;
      }
    }
    out.w[0] = s->target[0] & ~other[0];
    out.w[1] = s->target[1] & ~other[1];
    if (n_other_active == 0 && n_peers > 1) {
      uint64_t clamp[2] = {0, 0};
      for (int ccd = 0; ccd < SCL_NPHYS / SCL_CCD; ++ccd) {
        int phys[SCL_CCD], np = 0;
        for (int c = ccd * SCL_CCD; c < (ccd + 1) * SCL_CCD; ++c)
          if (scl_mask_has(r->shared, c)) phys[np++] = c;
        if (!np) continue;
        int pos = 0;
        for (int j = 0; j < n_peers; ++j) {
          int cnt = SCL_CCD / n_peers + (j < (SCL_CCD % n_peers) ? 1 : 0);
          int n = cnt * np / SCL_CCD;
          if (n < 1 && pos < np) n = 1;
          for (int t = 0; t < n && pos < np; ++t, ++pos) {
            if (j == my_peer_idx) {
              const int c = phys[pos];
              scl_mask_set(clamp, c);
              if (scl_mask_has(r->shared, c + SCL_NPHYS)) scl_mask_set(clamp, c + SCL_NPHYS);
            }
          }
        }
      }
      const uint64_t c0 = out.w[0] & clamp[0];
      const uint64_t c1 = out.w[1] & clamp[1];
      if (c0 | c1) {
        out.w[0] = c0;
        out.w[1] = c1;
      }
    }
    if (out.w[0] | out.w[1]) {
      scl_mask_store(s->held, out.w[0], out.w[1]);
      s->steps++;
      if (waited) s->waits++;
      scl_unlock(r);
      return out;
    }
    scl_mask_store(s->held, 0, 0);
    s->in_step = 0;
    s->end_ns = scl_now_ns();
    scl_unlock(r);
    waited = 1;
    sched_yield();
  }
}

static inline void scl_end_step(scl_region* r, int slot) {
  scl_slot* s = &r->slot[slot];
  __atomic_store_n(&s->end_ns, scl_now_ns(), __ATOMIC_RELEASE);
  __atomic_store_n(&s->in_step, 0u, __ATOMIC_RELEASE);
}

/* End a short layer step and immediately release held cores (keeps state=SCL_ACTIVE and fresh end_ns so
 * scl_arbitrate preserves this rank's target share across layers without blocking peer TP ranks or tce
 * while this rank waits on GPU/NVLink work). */
static inline void scl_end_step_release(scl_region* r, int slot) {
  scl_slot* s = &r->slot[slot];
  __atomic_store_n(&s->end_ns, scl_now_ns(), __ATOMIC_RELEASE);
  scl_mask_store(s->held, 0, 0);
  __atomic_store_n(&s->in_step, 0u, __ATOMIC_RELEASE);
}

/* No queued work: release everything now (the other engine gets all cores at its next step). */
static inline void scl_idle(scl_region* r, int slot) {
  scl_lock(r);
  scl_slot* s = &r->slot[slot];
  s->state = SCL_IDLE;
  s->in_step = 0;
  scl_mask_store(s->held, 0, 0);
  scl_arbitrate(r);
  scl_unlock(r);
}

/* Consistent copy of all slots (diagnostics, tests). */
static inline void scl_snapshot(scl_region* r, scl_slot* out /* [SCL_SLOTS] */) {
  scl_lock(r);
  memcpy(out, r->slot, sizeof r->slot);
  scl_unlock(r);
}

#ifdef __cplusplus
}
#endif
#endif /* STARGATE_CPU_LEASE_H */
