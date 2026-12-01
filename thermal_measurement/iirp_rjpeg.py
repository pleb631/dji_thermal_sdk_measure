"""SDK-free decoding and NumPy-vectorized measurement of the DJI IIRP R-JPEG layout."""

from collections.abc import Generator
from dataclasses import dataclass
from math import pow, sqrt

import numpy as np

from .iirp_emissivity import lookup_emissivity, lookup_emissivity_array
from .iirp_transmission import (
    TransmissionTable,
    prepare_humidity_correction,
    prepare_humidity_correction_array,
    restore_legacy_m2ea_calibration,
)
from .xts_radiance import ThermalArray

_KELVIN_OFFSET = 273.15
_TRANSMISSION_SCALE = 16384
_SNR_TABLE_OFFSET = 0x2000
_SNR_TABLE_COUNT = 3602
_SNR_TABLE_BYTES = _SNR_TABLE_COUNT * 2
_NUC_TABLE_COUNT = 1 << 14


def _float32(value: float) -> float:
    return float(np.float32(value))


def correct_temperature(
    apparent: float,
    emissivity: float,
    transmission: int,
    ambient: float,
    reflected: float | None = None,
) -> float:
    """Apply the IIRP radiance correction using a Q14 transmission value."""
    apparent = _float32(apparent)
    emissivity = _float32(emissivity)
    ambient = _float32(ambient)
    received = pow(_float32(apparent + _KELVIN_OFFSET), 4)
    air = pow(ambient + _KELVIN_OFFSET, 4)
    reflected_radiance = (
        None if reflected is None else pow(_float32(reflected) + _KELVIN_OFFSET, 4)
    )
    return _correct_radiance(
        received, emissivity, transmission, air, reflected_radiance
    )


def _correct_radiance(
    received: float,
    emissivity: float,
    transmission: int,
    air: float,
    reflected_radiance: float | None,
    return_kelvin: bool = False,
) -> float:
    if not 0 < transmission <= 0xFFFF or not 0 < emissivity <= 1:
        raise ValueError("Invalid IIRP transmission or emissivity")

    divisor = _float32(
        _float32(transmission * emissivity) * _float32(1.0 / _TRANSMISSION_SCALE)
    )
    if reflected_radiance is None:
        received -= air * (
            1.0
            - (
                divisor
                if return_kelvin
                else transmission * emissivity / _TRANSMISSION_SCALE
            )
        )
    else:
        reflected_weight = (1.0 - emissivity) * transmission
        received -= reflected_radiance * reflected_weight / _TRANSMISSION_SCALE
        received -= air * (1.0 - transmission / _TRANSMISSION_SCALE)

    kelvin = _float32(sqrt(sqrt(max(received, 0.0) / divisor)))
    return kelvin if return_kelvin else _float32(kelvin - _KELVIN_OFFSET)


class _ScalarFallback(Exception):
    """Raised when the vectorized LUT path cannot preserve scalar semantics."""


def _correct_radiance_array(
    received: np.ndarray,
    emissivity,
    transmission: np.ndarray,
    air: float,
    reflected_radiance: float | None,
    return_kelvin: bool = False,
) -> np.ndarray:
    """Array form of :func:`_correct_radiance` with identical float32 rounding."""
    if np.any((transmission <= 0) | (transmission > 0xFFFF)) or np.any(
        (emissivity <= 0) | (emissivity > 1)
    ):
        raise _ScalarFallback

    throughput = transmission.astype(np.float64) * emissivity
    if return_kelvin:
        divisor = (
            transmission.astype(np.float32)
            * np.asarray(emissivity, dtype=np.float32)
            * np.float32(1.0 / _TRANSMISSION_SCALE)
        ).astype(np.float64)
    else:
        divisor = (
            (throughput.astype(np.float32).astype(np.float64) / _TRANSMISSION_SCALE)
            .astype(np.float32)
            .astype(np.float64)
        )

    if reflected_radiance is None:
        received = received - air * (
            1.0 - (divisor if return_kelvin else throughput / _TRANSMISSION_SCALE)
        )
    else:
        reflected_weight = (1.0 - emissivity) * transmission
        received = (
            received - reflected_radiance * reflected_weight / _TRANSMISSION_SCALE
        )
        received = received - air * (1.0 - transmission / _TRANSMISSION_SCALE)

    kelvin = np.sqrt(np.sqrt(np.maximum(received, 0.0) / divisor))
    kelvin = kelvin.astype(np.float32)
    if return_kelvin:
        return kelvin.astype(np.float64)
    return (kelvin.astype(np.float64) - _KELVIN_OFFSET).astype(np.float32)


def _vector_values(
    low: int,
    high: int,
    table_lookup,
    humidity_correct,
    emissivity: float,
    emissivity_version: int,
    air: float,
    reflected_radiance: float | None,
) -> np.ndarray:
    """Build the IIRP output LUT for every raw code in ``[low, high]``."""
    codes = np.arange(low, high + 1, dtype=np.int64)
    apparent_kelvin = (
        (codes.astype(np.float64) / 16.0).astype(np.float32).astype(np.float64)
    )
    if emissivity_version == 0:
        effective = np.full(
            apparent_kelvin.shape, _float32(emissivity), dtype=np.float64
        )
    else:
        effective = (
            lookup_emissivity_array(
                apparent_kelvin, emissivity, emissivity_version, is_kelvin=True
            )
            .astype(np.float32)
            .astype(np.float64)
        )
    received = np.power(apparent_kelvin, 4.0)

    initial_transmission = table_lookup(apparent_kelvin)
    estimate_kelvin = _correct_radiance_array(
        received,
        effective,
        initial_transmission,
        air,
        reflected_radiance,
        return_kelvin=True,
    )
    transmission = table_lookup(estimate_kelvin)
    if humidity_correct is not None:
        transmission = humidity_correct(transmission, estimate_kelvin)
    changed = transmission != initial_transmission
    if np.any(changed):
        estimate_kelvin = estimate_kelvin.copy()
        estimate_kelvin[changed] = _correct_radiance_array(
            received[changed],
            effective[changed],
            transmission[changed],
            air,
            reflected_radiance,
            return_kelvin=True,
        )
    return np.maximum(
        (estimate_kelvin - _KELVIN_OFFSET).astype(np.float32),
        np.float32(-20.0),
    )


@dataclass
class IirpFrame:
    width: int
    height: int
    raw_values: np.ndarray
    measurement_fields: tuple
    calibration_payload: bytes


def _snr_span_to_tpd(
    header: bytes | memoryview,
    calibration: bytes,
    code_low: int,
    code_high: int,
) -> np.ndarray:
    """Map an inclusive 14-bit SNR code span to 14-bit TPD codes via APP5 NUC tables."""
    nuc_offset = _SNR_TABLE_OFFSET + _SNR_TABLE_BYTES * 2
    if len(calibration) < nuc_offset + _NUC_TABLE_COUNT * 2:
        raise ValueError("Truncated IIRP SNR-to-TPD calibration tables")

    sensor_temp = int.from_bytes(header[88:90], "little", signed=True)
    base_offset, kt_offset, _, scale = (
        int(x) for x in np.frombuffer(header, dtype="<u2", count=4, offset=90)
    )
    table_index = int(
        np.clip(
            (((scale * sensor_temp + 0x2000) >> 14) - kt_offset) + base_offset,
            0,
            _SNR_TABLE_COUNT - 2,
        )
    )

    kt_offset_bytes = _SNR_TABLE_OFFSET + table_index * 2
    bt_offset_bytes = _SNR_TABLE_OFFSET + _SNR_TABLE_BYTES + table_index * 2
    gain = int(
        np.frombuffer(calibration, dtype="<u2", count=1, offset=kt_offset_bytes)[0]
    )
    bias = int(
        np.frombuffer(calibration, dtype="<i2", count=1, offset=bt_offset_bytes)[0]
    )
    nuc_table = np.frombuffer(
        calibration, dtype="<u2", count=_NUC_TABLE_COUNT, offset=nuc_offset
    )

    snr_grid = np.arange(code_low, code_high + 1, dtype=np.int32)
    nuc_indices = ((snr_grid * gain + 0x2000) >> 14) + bias
    return nuc_table[np.clip(nuc_indices, 0, _NUC_TABLE_COUNT - 1)]


def _decode_snr_to_tpd(
    header: bytes | memoryview, calibration: bytes, raw_words: np.ndarray
) -> np.ndarray:
    """Map M5T APP3 SNR words to 14-bit TPD codes via APP5 NUC lookup tables."""
    snr_lut = _snr_span_to_tpd(header, calibration, 0, _NUC_TABLE_COUNT - 1)
    return snr_lut[raw_words >> 2]


def _jpeg_segments(
    data: bytes,
) -> Generator[tuple[int, bytes | memoryview], None, None]:
    if len(data) < 2 or data[0] != 0xFF or data[1] != 0xD8:
        raise ValueError("Expected a JPEG start marker")
    offset = 2
    length_data = len(data)
    view = memoryview(data)
    while offset < length_data:
        if data[offset] != 0xFF:
            raise ValueError("Invalid JPEG marker")
        while offset < length_data and data[offset] == 0xFF:
            offset += 1
        if offset == length_data:
            break
        marker = data[offset]
        offset += 1
        if marker == 0xDA:
            return
        if marker == 0xD9 or offset + 2 > length_data:
            break
        length = (data[offset] << 8) | data[offset + 1]
        end = offset + length
        if length < 2 or end > length_data:
            raise ValueError("Invalid JPEG segment length")
        yield marker, view[offset + 2 : end]
        offset = end
    raise ValueError("Missing JPEG start of scan")


class IirpHandler:
    """Object-oriented measurement handler for DJI IIRP R-JPEG frames."""

    _instance = None

    def __init__(self):
        self._lut = np.empty(1 << 14, dtype=np.float32)
        self._lut16 = np.empty(1 << 16, dtype=np.float32)

    @classmethod
    def get_instance(cls) -> "IirpHandler":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @staticmethod
    def can_handle(segments: list[tuple[int, bytes | memoryview]]) -> bool:
        is_xts = any(
            marker == 0xE2 and payload[:4] == b"Plug" for marker, payload in segments
        )
        is_girp = any(
            marker == 0xE4 and payload[:8] == b"\xff\xd2\xd1\xffgirp"
            for marker, payload in segments
        )
        is_hirp = any(
            marker == 0xE4 and payload[:8] == b"\xff\xd2\xd1\xffhirp"
            for marker, payload in segments
        )
        is_dirp = any(
            marker == 0xE4 and payload[:4] == b"\xaa\x55\x12\x06"
            for marker, payload in segments
        )
        return not (is_xts or is_girp or is_hirp or is_dirp)

    def _parse_frame_segments(
        self, data: bytes, segments: list[tuple[int, bytes | memoryview]] | None = None
    ) -> tuple[int, int, np.ndarray, tuple, bytes, bytes | memoryview | None]:
        if segments is None:
            segments = list(_jpeg_segments(data))

        sample_chunks = []
        header = None
        legacy_header = None
        calibration = bytearray()

        for marker, payload in segments:
            if marker == 0xE3:
                sample_chunks.append(payload)
            elif marker == 0xE4 and payload[:8] == b"\xff\xd2\xd1\xffiirp":
                if header is not None:
                    raise ValueError("Multiple IIRP headers")
                header = payload
            elif (
                marker == 0xE4
                and len(payload) == 224
                and payload[101:109] == b"Mini_640"
            ):
                if legacy_header is not None:
                    raise ValueError("Multiple legacy IIRP headers")
                legacy_header = payload
            elif marker == 0xE5:
                calibration.extend(payload)

        if header is not None and len(header) >= 161:
            width, height = (
                int(x) for x in np.frombuffer(header, dtype="<u2", count=2, offset=157)
            )
            measurement_fields = tuple(
                float(x) for x in np.frombuffer(header, dtype="<f4", count=5, offset=32)
            )
        elif header is None and legacy_header is not None:
            width, height = 640, 512
            measurement_fields = tuple(
                float(x)
                for x in np.frombuffer(legacy_header, dtype="<f4", count=5, offset=0)
            )
            calibration = restore_legacy_m2ea_calibration(calibration)
        else:
            raise ValueError("Missing or truncated IIRP header")

        samples = b"".join(sample_chunks)
        if width == 0 or height == 0 or len(samples) != 2 * width * height:
            raise ValueError("IIRP dimensions do not match the thermal payload")

        raw_words = np.frombuffer(samples, dtype="<u2")
        is_snr = (
            header is not None
            and int.from_bytes(header[153:157], "little") == 0x40300
            and int.from_bytes(header[94:96], "little") in (5, 12)
        )
        return (
            width,
            height,
            raw_words,
            measurement_fields,
            bytes(calibration),
            header if is_snr else None,
        )

    def decode_frame(
        self, data: bytes, segments: list[tuple[int, bytes | memoryview]] | None = None
    ) -> IirpFrame:
        width, height, raw_words, measurement_fields, calibration, snr_header = (
            self._parse_frame_segments(data, segments)
        )
        raw_values = (
            _decode_snr_to_tpd(snr_header, calibration, raw_words)
            if snr_header is not None
            else (raw_words >> 2)
        )
        return IirpFrame(width, height, raw_values, measurement_fields, calibration)

    def measure(
        self, data: bytes, segments: list[tuple[int, bytes | memoryview]] | None = None
    ) -> tuple[ThermalArray, tuple[int, int]]:
        width, height, raw_words, measurement_fields, calibration, snr_header = (
            self._parse_frame_segments(data, segments)
        )
        table = TransmissionTable(calibration)

        calibration_version = 0
        emissivity_enabled = emissivity_version = humidity_enabled = (
            humidity_version
        ) = 0
        reflection_enabled = reflection_version = 0

        if calibration[4:8] == b"\xff" * 4:
            calibration_version = int.from_bytes(calibration[2:4], "little")
            (
                emissivity_enabled,
                emissivity_version,
                humidity_enabled,
                humidity_version,
            ) = (
                int(x)
                for x in np.frombuffer(calibration, dtype="<u2", count=4, offset=8)
            )
            reflection_enabled, reflection_version = (
                int(x)
                for x in np.frombuffer(calibration, dtype="<u2", count=2, offset=20)
            )

        if calibration_version == 0x101:
            emissivity_enabled, emissivity_version = 1, 1
        if calibration_version <= 0x101:
            humidity_enabled, humidity_version = 1, 1
        elif calibration_version == 0x110:
            humidity_enabled, humidity_version = 1, 2
        elif calibration_version in (0x104, 0x113, 0x116, 0x119):
            humidity_enabled, humidity_version = 1, 3

        if reflection_enabled == 1 and reflection_version != 1:
            raise ValueError("Unsupported IIRP reflection calibration")

        ambient, distance, emissivity, humidity, reflection = measurement_fields
        air = pow(ambient + _KELVIN_OFFSET, 4)
        reflected_radiance = (
            pow(reflection + _KELVIN_OFFSET, 4) if reflection_enabled == 1 else None
        )

        # Shift away the 2 LSBs on min/max only, then expand the 14-bit LUT 4x into
        # _lut16 so the full frame is gathered in one pass without allocating raw_words >> 2.
        active_emissivity_version = emissivity_version if emissivity_enabled == 1 else 0
        code_low = int(raw_words.min()) >> 2
        code_high = int(raw_words.max()) >> 2
        if snr_header is not None:
            tpd_span = _snr_span_to_tpd(snr_header, calibration, code_low, code_high)
            low = int(tpd_span.min())
            high = int(tpd_span.max())
        else:
            tpd_span = None
            low = code_low
            high = code_high
        lut = self._lut

        try:
            lut[low : high + 1] = _vector_values(
                low,
                high,
                table.lookup_at_distance_array(distance, is_kelvin=True),
                (
                    prepare_humidity_correction_array(
                        distance, humidity, ambient, humidity_version, is_kelvin=True
                    )
                    if humidity_enabled == 1
                    else None
                ),
                emissivity,
                active_emissivity_version,
                air,
                reflected_radiance,
            )
        except _ScalarFallback:
            raw_values = (
                _decode_snr_to_tpd(snr_header, calibration, raw_words)
                if snr_header is not None
                else (raw_words >> 2)
            )
            self._fill_scalar_lut(
                lut,
                raw_values,
                table,
                ambient,
                distance,
                emissivity,
                humidity,
                humidity_version,
                humidity_enabled,
                air,
                reflected_radiance,
                active_emissivity_version,
            )

        span_temps = lut[tpd_span] if tpd_span is not None else lut[low : high + 1]
        lut16 = self._lut16
        lut16[code_low * 4 : (code_high + 1) * 4] = np.repeat(span_temps, 4)
        temperatures = lut16[raw_words]
        return temperatures.astype("<f4", copy=False).view(ThermalArray), (
            height,
            width,
        )

    def _fill_scalar_lut(
        self,
        lut,
        raw_values,
        table,
        ambient,
        distance,
        emissivity,
        humidity,
        humidity_version,
        humidity_enabled,
        air,
        reflected_radiance,
        active_emissivity_version,
    ):
        """Reference per-unique-code computation used when vectorization is unsafe."""
        table_lookup = table.lookup_at_distance(distance, is_kelvin=True)
        if humidity_enabled == 1:
            correct_hum = prepare_humidity_correction(
                distance, humidity, ambient, humidity_version, is_kelvin=True
            )

        raw_indices = raw_values.astype(np.intp, copy=False)
        unique_raws = np.flatnonzero(np.bincount(raw_indices)).tolist()
        for raw in unique_raws:
            apparent_kelvin = _float32(raw / 16.0)
            effective = _float32(
                lookup_emissivity(
                    apparent_kelvin,
                    emissivity,
                    active_emissivity_version,
                    is_kelvin=True,
                )
            )
            initial_transmission = table_lookup(apparent_kelvin)
            received = pow(apparent_kelvin, 4)
            estimate_kelvin = _correct_radiance(
                received,
                effective,
                initial_transmission,
                air,
                reflected_radiance,
                return_kelvin=True,
            )
            transmission = table_lookup(estimate_kelvin)
            if humidity_enabled == 1:
                transmission = correct_hum(transmission, estimate_kelvin)
            if transmission != initial_transmission:
                estimate_kelvin = _correct_radiance(
                    received,
                    effective,
                    transmission,
                    air,
                    reflected_radiance,
                    return_kelvin=True,
                )
            lut[raw] = max(_float32(estimate_kelvin - _KELVIN_OFFSET), -20.0)


def measure_float32(
    data: bytes, segments: list[tuple[int, bytes | memoryview]] | None = None
) -> tuple[ThermalArray, tuple[int, int]]:
    """Measure IIRP R-JPEG bytes using IirpHandler."""
    return IirpHandler.get_instance().measure(data, segments)
