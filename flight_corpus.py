"""Liftoff through splashdown on the clocks used by the mission reference tables."""

# NASA SP-4029, Apollo by the Numbers, Selected Mission Weights and Durations.
# https://www.nasa.gov/wp-content/uploads/2023/04/sp-4029.pdf
_DURATIONS = ("260:09:03", "147:00:42", "241:00:54", "192:03:23", "195:18:35",
              "244:36:25", "142:54:41", "216:01:58", "295:11:53", "265:51:05", "301:51:59")
FLIGHT_END = {str(m): sum(int(x) * scale for x, scale in zip(duration.split(":"), (3600, 60, 1)))
              for m, duration in enumerate(_DURATIONS, 7)}
# These two transcript clocks advanced during flight. Their splashdown calls use updated GET.
# https://ntrs.nasa.gov/api/citations/19740012387/downloads/19740012387.pdf (table 2-1)
# inputs/17/A17 master TEC and PAO utterances.csv, RECOV "SPLASH." at 304:31:59.
FLIGHT_END["14"] += 40*60 + 3
FLIGHT_END["17"] += (2*60 + 40)*60


def in_flight(mission, start_get, seconds=0):
    return start_get is not None and 0 <= start_get and start_get + seconds <= FLIGHT_END[str(mission)]
