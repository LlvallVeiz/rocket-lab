"""Physical constants used throughout rocket-lab.

All quantities are SI: metres, kilograms, seconds, newtons.

Sources / definitions
---------------------
* ``G0`` is the exact conventional standard acceleration of gravity,
  9.80665 m/s^2 (defined value used in the definition of specific impulse
  in seconds).
* ``EARTH_RADIUS_M`` is a mean Earth radius, 6 371 000 m.
* ``SEA_LEVEL_DENSITY_KG_M3`` = 1.225 kg/m^3 is the standard sea-level air
  density.
* ``SCALE_HEIGHT_M`` = 8 500 m is a commonly used *approximation* for the
  exponential atmosphere; the real atmosphere is not exactly exponential.
* ``SEA_LEVEL_PRESSURE_PA`` = 101 325 Pa is one standard atmosphere.
"""

G0 = 9.80665  # m/s^2, exact conventional standard gravity
EARTH_RADIUS_M = 6_371_000.0  # m, mean Earth radius
SEA_LEVEL_DENSITY_KG_M3 = 1.225  # kg/m^3
SCALE_HEIGHT_M = 8_500.0  # m, exponential-atmosphere approximation
SEA_LEVEL_PRESSURE_PA = 101_325.0  # Pa, 1 standard atmosphere

# Dry-air constants used only for the approximate speed of sound.
GAMMA_AIR = 1.4  # ratio of specific heats, dimensionless
GAS_CONSTANT_AIR = 287.05  # J/(kg*K), specific gas constant of dry air
SEA_LEVEL_TEMPERATURE_K = 288.15  # K
TEMPERATURE_LAPSE_RATE_K_PER_M = 0.0065  # K/m, troposphere approximation
TROPOPAUSE_TEMPERATURE_K = 216.65  # K, approximate floor temperature
