"""Atmospheric transmission lookup for IIRP calibration with JSON tables."""

import json
from bisect import bisect_right
from importlib.resources import files
from math import exp, log, pow

import numpy as np

_DATA_PATH = files(__package__) / "data" / "iirp_tables.json"
_JSON_TABLES = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
_M2EA_DEFAULT_GRID = bytes.fromhex(_JSON_TABLES["m2ea_default_grid_hex"])

_TEMPERATURES = tuple(
    value / 100 for value in (*range(24815, 82316, 2500), *range(87315, 187316, 5000))
)
_DISTANCES = (
    *(value / 100 for value in range(25, 121, 5)),
    *(value / 10 for value in range(13, 21)),
    *(value / 10 for value in range(22, 41, 2)),
    4.5,
    5,
    5.5,
    6,
    6.5,
    7,
    7.5,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    16,
    18,
    20,
    22,
    24,
    26,
    28,
    30,
    35,
    40,
    45,
    50,
    60,
    70,
    80,
    90,
    100,
    120,
    140,
    160,
    180,
    200,
    220,
    240,
    260,
    280,
    300,
    350,
    400,
    450,
    500,
    600,
    700,
    800,
    900,
    1000,
)
_LEGACY_TEMPERATURES = tuple(value / 100 for value in range(24815, 162316, 2500))


def restore_legacy_m2ea_calibration(calibration):
    """Restore the SDK's fallback grid for an erased legacy M2EA APP5 block."""
    if calibration.startswith(b"\xff" * 7424):
        return calibration[:256] + _M2EA_DEFAULT_GRID
    return calibration


def _float32(value):
    return float(np.float32(value))


def correct_humidity(
    transmission, apparent_celsius, distance, humidity, ambient, version
):
    """Adjust Q14 transmission for relative humidity as a fraction of one."""
    if version not in (1, 2, 3):
        raise ValueError("Unknown IIRP humidity calibration version")
    humidity, ambient, distance = map(_float32, (humidity, ambient, distance))
    if not 0 <= humidity <= 1:
        raise ValueError("Relative humidity must be between zero and one")

    pressure = _float32(611.2 * exp(17.67 * (ambient / (243.5 + ambient))) * humidity)
    pressure = min(max(pressure, 800), 3000 if version == 1 else 4000)
    pressure_ratio = _float32(pressure / 1425)
    kelvin = _float32(_float32(apparent_celsius) + 273.15)
    if kelvin < 273.15 or kelvin >= 1273.1501:
        coefficient = 0.0
    elif kelvin < 410.15:
        coefficient = _float32(0.01 * (pow(410.15 / kelvin, 4) - 1) - 0.04)
    else:
        coefficient = _float32(-0.003 * (pow(kelvin / 410.15, 4) - 1) - 0.04)
    if version != 1:
        coefficient = _float32(coefficient * (0.6 if version == 2 else 0.3))

    distance = max(distance, 1)
    if version != 1:
        distance = min(distance, 10)
    exponent = (1.4427 * log(distance)) * coefficient
    multiplier = _float32(pow(pressure_ratio, exponent))
    return int(_float32(transmission * multiplier)) & 0xFFFF


def prepare_humidity_correction(
    distance: float,
    humidity: float,
    ambient: float,
    version: int,
    is_kelvin: bool = False,
):
    """Precompute constant environmental factors for humidity correction."""
    if version not in (1, 2, 3):
        raise ValueError("Unknown IIRP humidity calibration version")
    humidity, ambient, distance = map(_float32, (humidity, ambient, distance))
    if not 0 <= humidity <= 1:
        raise ValueError("Relative humidity must be between zero and one")

    pressure = _float32(611.2 * exp(17.67 * (ambient / (243.5 + ambient))) * humidity)
    pressure = min(max(pressure, 800), 3000 if version == 1 else 4000)
    pressure_ratio = _float32(pressure / 1425)

    dist_eff = max(distance, 1)
    if version != 1:
        dist_eff = min(dist_eff, 10)
    dist_log = 1.4427 * log(dist_eff)
    scale = 0.6 if version == 2 else (0.3 if version == 3 else 1.0)

    def correct(transmission: int, apparent: float) -> int:
        kelvin = (
            _float32(apparent) if is_kelvin else _float32(_float32(apparent) + 273.15)
        )
        if kelvin < 273.15 or kelvin >= 1273.1501:
            coefficient = 0.0
        elif kelvin < 410.15:
            coefficient = _float32(0.01 * (pow(410.15 / kelvin, 4) - 1) - 0.04)
        else:
            coefficient = _float32(-0.003 * (pow(kelvin / 410.15, 4) - 1) - 0.04)
        if version != 1:
            coefficient = _float32(coefficient * scale)
        exponent = dist_log * coefficient
        multiplier = _float32(pow(pressure_ratio, exponent))
        return int(_float32(transmission * multiplier)) & 0xFFFF

    return correct


def prepare_humidity_correction_array(
    distance, humidity, ambient, version, is_kelvin=False
):
    """Array form of :func:`prepare_humidity_correction` for a batch of temperatures."""
    if version not in (1, 2, 3):
        raise ValueError("Unknown IIRP humidity calibration version")
    humidity, ambient, distance = map(_float32, (humidity, ambient, distance))
    if not 0 <= humidity <= 1:
        raise ValueError("Relative humidity must be between zero and one")

    pressure = _float32(611.2 * exp(17.67 * (ambient / (243.5 + ambient))) * humidity)
    pressure = min(max(pressure, 800), 3000 if version == 1 else 4000)
    pressure_ratio = _float32(pressure / 1425)

    dist_eff = max(distance, 1)
    if version != 1:
        dist_eff = min(dist_eff, 10)
    dist_log = 1.4427 * log(dist_eff)
    scale = 0.6 if version == 2 else (0.3 if version == 3 else 1.0)

    def correct(transmission, apparent):
        kelvin = np.asarray(apparent, dtype=np.float64)
        if is_kelvin:
            kelvin = kelvin.astype(np.float32).astype(np.float64)
        else:
            kelvin = (
                (kelvin.astype(np.float32).astype(np.float64) + 273.15)
                .astype(np.float32)
                .astype(np.float64)
            )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            cold = 0.01 * (np.power(410.15 / kelvin, 4.0) - 1.0) - 0.04
            hot = -0.003 * (np.power(kelvin / 410.15, 4.0) - 1.0) - 0.04
        coefficient = np.where(
            kelvin < 273.15,
            0.0,
            np.where(kelvin >= 1273.1501, 0.0, np.where(kelvin < 410.15, cold, hot)),
        )
        coefficient = coefficient.astype(np.float32).astype(np.float64)
        if version != 1:
            coefficient = (coefficient * scale).astype(np.float32).astype(np.float64)
        exponent = dist_log * coefficient
        multiplier = (
            np.power(pressure_ratio, exponent).astype(np.float32).astype(np.float64)
        )
        product = np.asarray(transmission, dtype=np.float64) * multiplier
        product = product.astype(np.float32).astype(np.float64)
        return np.trunc(product).astype(np.int64) & 0xFFFF

    return correct


class TransmissionTable:
    def __init__(self, calibration):
        has_header = calibration[4:8] == b"\xff" * 4
        version = int.from_bytes(calibration[2:4], "little") if has_header else 0
        offset = 256 if has_header else 0
        if version <= 0x3F:
            self._temperatures = _LEGACY_TEMPERATURES
            self._distances = _DISTANCES[:64]
        elif version <= 0x100:
            self._temperatures = _LEGACY_TEMPERATURES[:42]
            self._distances = _DISTANCES
        else:
            self._temperatures = _TEMPERATURES
            self._distances = _DISTANCES

        self._columns = len(self._distances)
        self._temperature_index = tuple(map(_float32, self._temperatures))
        self._distance_index = tuple(map(_float32, self._distances))
        self._temperatures_np = np.array(self._temperatures, dtype=np.float64)
        self._temperature_index_np = np.array(self._temperature_index, dtype=np.float64)
        total_elements = len(self._temperatures) * self._columns
        if len(calibration) < offset + total_elements * 2:
            raise ValueError("Truncated IIRP transmission table")
        self._values = np.frombuffer(
            calibration, dtype="<u2", count=total_elements, offset=offset
        )

    def lookup_at_distance(self, distance: float, is_kelvin: bool = False):
        """Return a bound lookup function with distance weights precalculated."""
        dist_f = _float32(distance)
        column = max(0, bisect_right(self._distance_index, dist_f) - 1)
        end_column = column == self._columns - 1
        cols = self._columns
        temps = self._temperatures
        t_index = self._temperature_index
        num_rows = len(temps)
        grid = self._values.reshape(num_rows, cols)
        # Only these columns contribute. Use Python integers in the scalar
        # loop so each term still multiplies by a double without NumPy dispatch.
        first_column = grid[:, column].tolist()

        if not end_column:
            second_column = grid[:, column + 1].tolist()
            d0, d1 = self._distances[column], self._distances[column + 1]
            d1_minus_dist = d1 - dist_f
            dist_minus_d0 = dist_f - d0
            d_span = d1 - d0

        def lookup(apparent: float) -> int:
            kelvin = (
                _float32(apparent)
                if is_kelvin
                else _float32(_float32(apparent) + 273.15)
            )
            row = max(0, bisect_right(t_index, kelvin) - 1)
            end_row = row == num_rows - 1

            a = first_column[row]
            if end_row and end_column:
                return grid[row, column]
            if end_row:
                return int(a * (d1_minus_dist / d_span) + a * (dist_minus_d0 / d_span))
            if end_column:
                t0, t1 = temps[row], temps[row + 1]
                c = first_column[row + 1]
                return int(
                    a * ((t1 - kelvin) / (t1 - t0)) + c * ((kelvin - t0) / (t1 - t0))
                )

            t0, t1 = temps[row], temps[row + 1]
            b = second_column[row]
            c = first_column[row + 1]
            d = second_column[row + 1]
            area = (t1 - t0) * d_span
            return int(
                a * ((t1 - kelvin) * d1_minus_dist / area)
                + b * ((t1 - kelvin) * dist_minus_d0 / area)
                + c * ((kelvin - t0) * d1_minus_dist / area)
                + d * ((kelvin - t0) * dist_minus_d0 / area)
                + 0.5
            )

        return lookup

    def lookup_at_distance_array(self, distance, is_kelvin=False):
        """Return a bound lookup function operating on temperature arrays."""
        dist_f = _float32(distance)
        column = max(0, bisect_right(self._distance_index, dist_f) - 1)
        end_column = column == self._columns - 1
        num_rows = len(self._temperatures)
        temps = self._temperatures_np
        t_index = self._temperature_index_np
        grid = self._values.reshape(num_rows, self._columns)
        first_column = grid[:, column].astype(np.float64)
        last_row = num_rows - 1

        if not end_column:
            second_column = grid[:, column + 1].astype(np.float64)
            d0, d1 = self._distances[column], self._distances[column + 1]
            d1_minus_dist = d1 - dist_f
            dist_minus_d0 = dist_f - d0
            d_span = d1 - d0

        def lookup(apparent):
            kelvin = np.asarray(apparent, dtype=np.float64)
            if is_kelvin:
                kelvin = kelvin.astype(np.float32).astype(np.float64)
            else:
                kelvin = (
                    (kelvin.astype(np.float32).astype(np.float64) + 273.15)
                    .astype(np.float32)
                    .astype(np.float64)
                )
            row = np.searchsorted(t_index, kelvin, side="right") - 1
            np.maximum(row, 0, out=row)
            end_row = row == last_row
            next_row = np.minimum(row + 1, last_row)
            a = first_column[row]
            t0 = temps[row]
            t1 = temps[next_row]
            with np.errstate(divide="ignore", invalid="ignore"):
                if end_column:
                    c = first_column[next_row]
                    interpolated = a * ((t1 - kelvin) / (t1 - t0)) + c * (
                        (kelvin - t0) / (t1 - t0)
                    )
                    result = np.where(end_row, a, interpolated)
                else:
                    b = second_column[row]
                    c = first_column[next_row]
                    d = second_column[next_row]
                    area = (t1 - t0) * d_span
                    row_end = a * (d1_minus_dist / d_span) + a * (
                        dist_minus_d0 / d_span
                    )
                    bilinear = (
                        a * ((t1 - kelvin) * d1_minus_dist / area)
                        + b * ((t1 - kelvin) * dist_minus_d0 / area)
                        + c * ((kelvin - t0) * d1_minus_dist / area)
                        + d * ((kelvin - t0) * dist_minus_d0 / area)
                        + 0.5
                    )
                    result = np.where(end_row, row_end, bilinear)
            return np.trunc(result).astype(np.int64)

        return lookup

    def lookup(self, apparent_celsius, distance):
        """Interpolate the transmission represented as an unsigned Q14 value."""
        kelvin = _float32(_float32(apparent_celsius) + 273.15)
        distance = _float32(distance)
        temperatures, distances = self._temperatures, self._distances
        row = max(0, bisect_right(self._temperature_index, kelvin) - 1)
        column = max(0, bisect_right(self._distance_index, distance) - 1)
        index = row * self._columns + column
        end_row = row == len(temperatures) - 1
        end_column = column == self._columns - 1
        a = self._values[index]
        if end_row and end_column:
            return a
        if end_row:
            d0, d1 = distances[column], distances[column + 1]
            # The SDK reads the same terminal-row cell for both weights.
            return int(
                a * ((d1 - distance) / (d1 - d0)) + a * ((distance - d0) / (d1 - d0))
            )
        if end_column:
            t0, t1 = temperatures[row], temperatures[row + 1]
            c = self._values[index + self._columns]
            return int(
                a * ((t1 - kelvin) / (t1 - t0)) + c * ((kelvin - t0) / (t1 - t0))
            )

        t0, t1 = temperatures[row], temperatures[row + 1]
        d0, d1 = distances[column], distances[column + 1]
        b = self._values[index + 1]
        c, d = (
            self._values[index + self._columns],
            self._values[index + self._columns + 1],
        )
        area = (t1 - t0) * (d1 - d0)
        return int(
            a * ((t1 - kelvin) * (d1 - distance) / area)
            + b * ((t1 - kelvin) * (distance - d0) / area)
            + c * ((kelvin - t0) * (d1 - distance) / area)
            + d * ((kelvin - t0) * (distance - d0) / area)
            + 0.5
        )
