// os_signpost intervals for dlmeval/profile/ranges.py (DLM_PROFILE=signpost: the Metal traced runs). Built by
// scripts/01_setup.sh metal into .run/libdlmsignpost.dylib:
//   clang -O2 -dynamiclib -o .run/libdlmsignpost.dylib dlmeval/profile/signpost.c
// Not committed as a binary. Subsystem "dlm.profile", category "ranges"; the interval name is the
// fixed "range" and the message carries "name|k=v,..." (os_signpost names must be literals).
#include <os/signpost.h>
#include <stdint.h>

static os_log_t dlm_log(void) {
  static os_log_t log = NULL;
  if (!log) log = os_log_create("dlm.profile", "ranges");
  return log;
}

uint64_t dlm_sp_begin(const char *msg) {
  os_log_t log = dlm_log();
  os_signpost_id_t id = os_signpost_id_generate(log);
  os_signpost_interval_begin(log, id, "range", "%{public}s", msg);
  return (uint64_t)id;
}

void dlm_sp_end(uint64_t id, const char *msg) {
  os_signpost_interval_end(dlm_log(), (os_signpost_id_t)id, "range", "%{public}s", msg);
}
