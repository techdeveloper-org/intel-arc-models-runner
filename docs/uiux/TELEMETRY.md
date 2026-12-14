# Cockpit telemetry: measured, or explicitly absent

Component 2 of the UI rebuild. Rule applied: a number appears only if a sensor
returned it; otherwise the field renders `n/a` with the driver's own reason.

## Endpoint

`GET /api/telemetry` -> `arc_runner.devices.telemetry.collect_silicon_telemetry()`

| Field | Source | Unit |
|---|---|---|
| `memory_total_mb` | Level Zero core API (`zeDeviceGetMemoryProperties`) | MB |
| `memory_free_mb` | Sysman `zesMemoryGetState` (on-board modules only) | MB |
| `frequency_mhz` | Sysman `zesDeviceEnumFrequencyDomains` | MHz |
| `package_power_w` | Sysman energy counters, two samples (`sample_interval_s`) | W |
| `temperature_c` | Sysman temperature sensors | C |
| `derived.memory_used_mb/_pct` | total - free, only when **both** are valid | MB / % |
| `npu` | this process's resident engines (`ModelManager.loaded_models`) | state |

Every metric carries `valid` and, when false, `reason`. The NPU block states
plainly that Level Zero exposes no NPU utilisation counter, so the card shows
`IDLE` / `LOADED` and the engines actually resident - never a percentage.

## Measured on this machine (Core Ultra 5 125H iGPU)

| Metric | Reading | Note |
|---|---|---|
| Device memory total | 8015 MB | measured, shown as 7.8 GB |
| Free on-board memory | `n/a` | "only system memory modules exist: an integrated GPU has no on-board free memory" |
| Core frequency | 150-200 MHz idle | measured live |
| Package power | 0.4 W idle | measured from energy counters |
| Core temperature | `n/a` | "zesDeviceEnumTemperatureSensors reported no components" |
| Device memory used % | not shown | needs total **and** free; the ring stays empty by design |
| NPU state | idle, engines: none | utilisation unavailable by driver, stated in the card |

## What was removed

`app.js` previously painted `gpuPct = 0.28` and `npuPct = 0.35 / 0.05` - invented
numbers presented as live telemetry. They are gone, and
`tests/test_telemetry_honesty.py` fails if a hard-coded utilisation literal ever
returns.

## Open question for the owner

On an integrated GPU there is no free on-board memory to read, so the ring cannot
honestly show a percentage from Level Zero alone. Options: read OS available
physical memory (Windows `GlobalMemoryStatusEx` via ctypes, no new dependency) and
label the ring "system memory", or keep the ring empty on iGPUs.

## iGPU fallback (decided and shipped)

An integrated GPU has no free on-board memory, so the ring had nothing honest to
show. `read_system_memory()` now reads OS physical memory (`GlobalMemoryStatusEx`
on Windows via ctypes - no new dependency, `/proc/meminfo` on Linux) and the
derivation picks a source explicitly:

1. `memory_source = "device"` when Level Zero gives a total **and** a free reading;
2. `memory_source = "system"` when only OS memory is available (iGPU case), and the
   ring label switches to `SYSTEM MEMORY`;
3. `memory_source = null` when neither pair is complete - the ring stays empty.

Measured on this machine after the change:

| Field | Value |
|---|---|
| `derived.memory_source` | `system` |
| `derived.memory_used_pct` | 81.3% (ring shows 83%, bar caption 13 GB of 15.8 GB) |
| sparkline | last 40 measured samples, cleared whenever the metric stops being measurable |
| page scroll at 1440x900 | 47 px (was 0 with the 3 static rows; 5 measured rows + trace cost 47 px) |

The GPU card now separates **capability** (architecture, USM, DPAS - one caption line)
from **telemetry** (device memory, free, frequency, power, temperature - measured rows).
